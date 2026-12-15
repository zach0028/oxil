//! FITQ v1.0 header record, layout, integrity, source-file, and value validation (§3-§5, §11.1).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde_json::{Map, Value};

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_TILE_VALUES, TrellisCode, check_ring_pad_bits, f16_is_finite, f16_is_zero, row_words,
};
use crate::fitq::container::{
    FitqPartSpan, FitqSourceFile, FitqTensorKind, FitqTensorRecord, bytes_to_u32_vec, refuse,
};
use crate::fitq::json_scan::object_spans_at;
use crate::fitq::rotation::FitqExactDType;
use crate::fitq::sha256::{Sha256, hex_lower};

pub(super) const fn align64(x: usize) -> usize {
    (x + 63) & !63
}

pub(super) fn json_exact_u64(v: Option<&Value>) -> Option<u64> {
    let n = v?.as_number()?;
    if n.is_f64() {
        return None;
    }
    n.as_u64()
}

pub(super) fn json_exact_i64(v: Option<&Value>) -> Option<i64> {
    let n = v?.as_number()?;
    if n.is_f64() {
        return None;
    }
    n.as_i64()
}

pub(super) fn json_exact_usize(v: Option<&Value>) -> Option<usize> {
    usize::try_from(json_exact_u64(v)?).ok()
}

pub(super) fn json_exact_real(v: Option<&Value>) -> Option<f64> {
    let n = v?.as_number()?;
    if !n.is_f64() {
        return None;
    }
    n.as_f64()
}

pub(super) fn parse_record(
    name: &str,
    val: &Value,
    all_tensors: &Map<String, Value>,
) -> Result<FitqTensorRecord, ModelError> {
    let f = format!("tensors[{name:?}]");
    let rec = val
        .as_object()
        .ok_or_else(|| refuse(&f, "record is not an object"))?;
    let kind_str = rec
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{f}.kind"), "missing or not a string"))?;
    let layer = json_exact_i64(rec.get("layer"))
        .ok_or_else(|| refuse(&format!("{f}.layer"), "missing or not an integer"))?;
    let role = rec
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{f}.role"), "missing or not a string"))?
        .to_owned();
    let shape = parse_shape(rec.get("shape"), &f)?;
    let parts = parse_parts(rec.get("parts"), &f)?;

    validate_record_key_set(rec, kind_str, &f)?;

    let kind = match kind_str {
        "packed" => {
            let (rows, cols) = validate_matrix_shape(&shape, &f)?;
            let (rot_in, rot_out, sign_in) = parse_matrix_rot(rec, rows, cols, all_tensors, &f)?;
            let (code, effort, unit) = parse_code_fields(rec, &f)?;
            FitqTensorKind::Packed {
                code,
                effort,
                unit,
                rot_in,
                rot_out,
                sign_in,
            }
        }
        "plain8" => {
            let (rows, cols) = validate_matrix_shape(&shape, &f)?;
            let (rot_in, rot_out, sign_in) = parse_matrix_rot(rec, rows, cols, all_tensors, &f)?;
            FitqTensorKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            }
        }
        "int8row" => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(refuse(
                    &format!("{f}.shape"),
                    "int8row requires [R, d] with R, d >= 1",
                ));
            }
            FitqTensorKind::Int8Row
        }
        "packedrow" => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || !shape[1].is_multiple_of(32) {
                return Err(refuse(
                    &format!("{f}.shape"),
                    "packedrow requires [R, d] with R >= 1, d >= 32, d % 32 == 0 (§5.6)",
                ));
            }
            let (code, effort, unit) = parse_code_fields(rec, &f)?;
            FitqTensorKind::PackedRow { code, effort, unit }
        }
        "exact" => {
            let elems = checked_shape_product(&shape)
                .ok_or_else(|| refuse(&format!("{f}.shape"), "shape product overflow"))?;
            if elems == 0 {
                return Err(refuse(&format!("{f}.shape"), "exact tensor has 0 elements"));
            }
            let dt_str = rec
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| refuse(&format!("{f}.dtype"), "not a string"))?;
            let dtype = FitqExactDType::from_str_name(dt_str).ok_or_else(|| {
                refuse(&format!("{f}.dtype"), &format!("unknown dtype {dt_str:?}"))
            })?;
            FitqTensorKind::Exact { dtype }
        }
        "signs" => {
            let n = json_exact_usize(rec.get("n"))
                .ok_or_else(|| refuse(&format!("{f}.n"), "not an integer >= 0"))?;
            let block = json_exact_usize(rec.get("block"))
                .ok_or_else(|| refuse(&format!("{f}.block"), "not an integer >= 0"))?;
            if shape.len() != 1 || shape[0] != n || n == 0 {
                return Err(refuse(
                    &format!("{f}.n"),
                    "n must equal shape[0] and be >= 1",
                ));
            }
            if block == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
                return Err(refuse(
                    &format!("{f}.block"),
                    &format!("block={block} must be a power of two dividing n={n}"),
                ));
            }
            FitqTensorKind::Signs { n, block }
        }
        other => {
            return Err(refuse(
                &format!("{f}.kind"),
                &format!("unknown kind {other:?}"),
            ));
        }
    };

    let want_parts = expected_part_sizes(&kind, &shape)?;
    if parts.len() != want_parts.len() {
        return Err(refuse(
            &format!("{f}.parts"),
            "unexpected or missing parts for kind",
        ));
    }
    for (pn, want_nb) in want_parts {
        let Some(span) = parts.get(pn) else {
            return Err(refuse(
                &format!("{f}.parts"),
                &format!("missing part {pn:?}"),
            ));
        };
        if span.nbytes != want_nb {
            return Err(refuse(
                &format!("{f}.parts[{pn:?}]"),
                &format!("nbytes {} != expected {want_nb}", span.nbytes),
            ));
        }
    }

    Ok(FitqTensorRecord {
        layer,
        role,
        shape,
        parts,
        kind,
    })
}

fn validate_record_key_set(
    rec: &Map<String, Value>,
    kind_str: &str,
    field: &str,
) -> Result<(), ModelError> {
    let extra: &[&str] = match kind_str {
        "packed" => &[
            "code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in",
        ],
        "plain8" => &["rot_in", "rot_out", "sign_in"],
        "int8row" => &[],
        "packedrow" => &["code", "effort", "unit", "centre", "L", "kS", "V"],
        "exact" => &["dtype"],
        "signs" => &["n", "block"],
        other => {
            return Err(refuse(
                &format!("{field}.kind"),
                &format!("unknown kind {other:?}"),
            ));
        }
    };
    let mut want: HashSet<&str> = ["kind", "layer", "role", "shape", "parts"]
        .into_iter()
        .collect();
    want.extend(extra.iter().copied());
    let have: HashSet<&str> = rec.keys().map(String::as_str).collect();
    if have != want {
        return Err(refuse(
            field,
            &format!("record keys mismatch for kind {kind_str:?}"),
        ));
    }
    Ok(())
}

fn parse_shape(val: Option<&Value>, field: &str) -> Result<Vec<usize>, ModelError> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| refuse(&format!("{field}.shape"), "not an array"))?;
    let mut shape = Vec::with_capacity(arr.len());
    for item in arr {
        let d = json_exact_usize(Some(item))
            .ok_or_else(|| refuse(&format!("{field}.shape"), "dimension not integer >= 0"))?;
        shape.push(d);
    }
    Ok(shape)
}

fn parse_parts(
    val: Option<&Value>,
    field: &str,
) -> Result<BTreeMap<String, FitqPartSpan>, ModelError> {
    let obj = val
        .and_then(Value::as_object)
        .ok_or_else(|| refuse(&format!("{field}.parts"), "not an object"))?;
    let mut out = BTreeMap::new();
    for (pn, pv) in obj {
        let arr = pv.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            refuse(
                &format!("{field}.parts[{pn:?}]"),
                "expected [offset, nbytes]",
            )
        })?;
        let offset = json_exact_usize(arr.first())
            .ok_or_else(|| refuse(&format!("{field}.parts[{pn:?}]"), "offset not integer >= 0"))?;
        let nbytes = json_exact_usize(arr.get(1))
            .ok_or_else(|| refuse(&format!("{field}.parts[{pn:?}]"), "nbytes not integer >= 0"))?;
        out.insert(pn.clone(), FitqPartSpan { offset, nbytes });
    }
    Ok(out)
}

fn validate_matrix_shape(shape: &[usize], field: &str) -> Result<(usize, usize), ModelError> {
    if shape.len() != 2
        || shape[0] < 16
        || shape[1] < 16
        || !shape[0].is_multiple_of(16)
        || !shape[1].is_multiple_of(16)
    {
        return Err(refuse(
            &format!("{field}.shape"),
            "matrix shape must be [N, K] positive multiples of 16",
        ));
    }
    Ok((shape[0], shape[1]))
}

fn parse_matrix_rot(
    rec: &Map<String, Value>,
    rows: usize,
    cols: usize,
    all_tensors: &Map<String, Value>,
    field: &str,
) -> Result<(usize, usize, Option<String>), ModelError> {
    let rot_in = json_exact_usize(rec.get("rot_in"))
        .ok_or_else(|| refuse(&format!("{field}.rot_in"), "not an integer"))?;
    let rot_out = json_exact_usize(rec.get("rot_out"))
        .ok_or_else(|| refuse(&format!("{field}.rot_out"), "not an integer"))?;
    if rot_in == 0 || !rot_in.is_power_of_two() || !cols.is_multiple_of(rot_in) {
        return Err(refuse(
            &format!("{field}.rot_in"),
            "not a power of two dividing K",
        ));
    }
    if rot_out == 0 || !rot_out.is_power_of_two() || !rows.is_multiple_of(rot_out) {
        return Err(refuse(
            &format!("{field}.rot_out"),
            "not a power of two dividing N",
        ));
    }
    let sign_in = match rec.get("sign_in") {
        Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        _ => {
            return Err(refuse(
                &format!("{field}.sign_in"),
                "must be string or null",
            ));
        }
    };
    if sign_in.is_none() != (rot_in == 1) {
        return Err(refuse(
            &format!("{field}.sign_in"),
            "sign_in must be null iff rot_in == 1",
        ));
    }
    if let Some(ref sn) = sign_in {
        let target = all_tensors
            .get(sn)
            .and_then(Value::as_object)
            .ok_or_else(|| refuse(&format!("{field}.sign_in"), &format!("{sn:?} missing")))?;
        if target.get("kind").and_then(Value::as_str) != Some("signs") {
            return Err(refuse(
                &format!("{field}.sign_in"),
                "target is not kind 'signs'",
            ));
        }
        if json_exact_usize(target.get("n")) != Some(cols)
            || json_exact_usize(target.get("block")) != Some(rot_in)
        {
            return Err(refuse(
                &format!("{field}.sign_in"),
                "target signs (n, block) does not match (K, rot_in)",
            ));
        }
    }
    Ok((rot_in, rot_out, sign_in))
}

#[allow(clippy::cast_possible_truncation)]
fn parse_code_fields(
    rec: &Map<String, Value>,
    field: &str,
) -> Result<(TrellisCode, String, f32), ModelError> {
    let code_str = rec
        .get("code")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{field}.code"), "not a string"))?;
    let code = TrellisCode::from_str_name(code_str).ok_or_else(|| {
        refuse(
            &format!("{field}.code"),
            &format!("unknown code {code_str:?}"),
        )
    })?;
    let effort = rec
        .get("effort")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{field}.effort"), "not a string"))?
        .to_owned();
    if json_exact_usize(rec.get("L")) != Some(code.window_bits()) {
        return Err(refuse(
            &format!("{field}.L"),
            "L does not match code constant",
        ));
    }
    if json_exact_usize(rec.get("kS")) != Some(code.step_bits()) {
        return Err(refuse(
            &format!("{field}.kS"),
            "kS does not match code constant",
        ));
    }
    if json_exact_usize(rec.get("V")) != Some(4) {
        return Err(refuse(&format!("{field}.V"), "V must equal 4"));
    }
    let centre = json_exact_real(rec.get("centre"))
        .ok_or_else(|| refuse(&format!("{field}.centre"), "must be a JSON real"))?;
    if (centre - f64::from(code.centre())).abs() != 0.0 {
        return Err(refuse(
            &format!("{field}.centre"),
            "centre does not match code constant",
        ));
    }
    let unit_f64 = json_exact_real(rec.get("unit"))
        .ok_or_else(|| refuse(&format!("{field}.unit"), "must be a JSON real"))?;
    if !unit_f64.is_finite() || unit_f64 <= 0.0 {
        return Err(refuse(
            &format!("{field}.unit"),
            "must be finite and positive",
        ));
    }
    let unit = unit_f64 as f32;
    if (f64::from(unit) - unit_f64).abs() != 0.0 {
        return Err(refuse(
            &format!("{field}.unit"),
            "unit is not an exact fp32 value (§6.7)",
        ));
    }
    Ok((code, effort, unit))
}

fn expected_part_sizes(
    kind: &FitqTensorKind,
    shape: &[usize],
) -> Result<Vec<(&'static str, usize)>, ModelError> {
    let mut out = Vec::new();
    match kind {
        FitqTensorKind::Packed { code, rot_out, .. } => {
            let (rows, cols) = (shape[0], shape[1]);
            out.push(("s_row", 2 * rows));
            out.push(("streams", (rows / 16) * (cols / 16) * code.tile_words() * 4));
            if *rot_out > 1 {
                out.push(("out_signs", 4 * rows.div_ceil(32)));
            }
        }
        FitqTensorKind::Plain8 { rot_out, .. } => {
            let (rows, cols) = (shape[0], shape[1]);
            out.push(("s_row", 2 * rows));
            out.push(("u8", rows * cols));
            if *rot_out > 1 {
                out.push(("out_signs", 4 * rows.div_ceil(32)));
            }
        }
        FitqTensorKind::Int8Row => {
            out.push(("scale", 2 * shape[0]));
            out.push(("u8", shape[0] * shape[1]));
        }
        FitqTensorKind::PackedRow { code, .. } => {
            let rw = row_words(shape[1], *code)?;
            out.push(("scale", 2 * shape[0]));
            out.push(("streams", 4 * shape[0] * rw));
        }
        FitqTensorKind::Exact { dtype } => {
            let elems = checked_shape_product(shape)
                .ok_or_else(|| refuse("shape", "shape product overflow"))?;
            let nb = elems
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| refuse("parts.data", "byte size overflow"))?;
            out.push(("data", nb));
        }
        FitqTensorKind::Signs { n, .. } => {
            out.push(("bits", 4 * n.div_ceil(32)));
        }
    }
    Ok(out)
}

fn checked_shape_product(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

pub(super) fn check_layout(
    tensors: &BTreeMap<String, FitqTensorRecord>,
    payload: &[u8],
) -> Result<(), ModelError> {
    let mut end = 0usize;
    let mut first = true;
    for (name, rec) in tensors {
        for (pn, span) in &rec.parts {
            let want = if first { 0 } else { align64(end) };
            first = false;
            if span.offset != want {
                return Err(refuse(
                    &format!("tensors[{name:?}].parts[{pn:?}]"),
                    &format!("offset {} != expected {want}", span.offset),
                ));
            }
            let part_end = span
                .offset
                .checked_add(span.nbytes)
                .ok_or_else(|| refuse("parts", "offset + nbytes overflow"))?;
            if part_end > payload.len() {
                return Err(refuse(
                    &format!("tensors[{name:?}].parts[{pn:?}]"),
                    "runs past end of file",
                ));
            }
            if span.offset > end && payload[end..span.offset].iter().any(|&b| b != 0) {
                return Err(refuse(
                    &format!("tensors[{name:?}].parts[{pn:?}]"),
                    "non-zero gap byte before part",
                ));
            }
            end = part_end;
        }
    }
    if payload.len() != end {
        return Err(refuse(
            "file size",
            &format!(
                "{} trailing bytes after last part",
                payload.len().saturating_sub(end)
            ),
        ));
    }
    Ok(())
}

pub(super) fn check_integrity(
    meta: &Map<String, Value>,
    tensors: &BTreeMap<String, FitqTensorRecord>,
    text_bytes: &[u8],
    top_spans: &HashMap<String, (usize, usize)>,
    payload: &[u8],
    verify_hashes: bool,
) -> Result<(String, String), ModelError> {
    for forbidden in ["sizes", "stats"] {
        if meta.contains_key(forbidden) {
            return Err(refuse(
                &format!("meta.{forbidden}"),
                "forbidden in FITQ header (§4.2.1)",
            ));
        }
    }
    let ts_obj = meta
        .get("tensor_sha256")
        .and_then(Value::as_object)
        .ok_or_else(|| refuse("meta.tensor_sha256", "missing or not an object"))?;
    if ts_obj.len() != tensors.len() || !tensors.keys().all(|k| ts_obj.contains_key(k)) {
        return Err(refuse(
            "meta.tensor_sha256",
            "keys must match tensors exactly",
        ));
    }

    let meta_span = top_spans
        .get("meta")
        .ok_or_else(|| refuse("meta", "missing meta byte span"))?;
    let tensors_span = top_spans
        .get("tensors")
        .ok_or_else(|| refuse("tensors", "missing tensors byte span"))?;
    let msp = object_spans_at(text_bytes, meta_span.0)?;
    let ts_span = msp
        .get("tensor_sha256")
        .ok_or_else(|| refuse("meta.tensor_sha256", "missing byte span"))?;
    let sig_span = msp
        .get("signature")
        .ok_or_else(|| refuse("meta.signature", "missing byte span"))?;

    let sig_raw = text_bytes
        .get(sig_span.0..sig_span.1)
        .ok_or_else(|| refuse("meta.signature", "span out of bounds"))?;
    if sig_raw.len() != 66
        || sig_raw[0] != b'"'
        || sig_raw[65] != b'"'
        || !is_lower_hex64(&sig_raw[1..65])
    {
        return Err(refuse("meta.signature", "must be 64 lowercase hex digits"));
    }
    let expected_sig = meta
        .get("signature")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("meta.signature", "not a string"))?;
    let mut sig_hasher = Sha256::new();
    sig_hasher.update(&text_bytes[..=sig_span.0]);
    sig_hasher.update(&[b'0'; 64]);
    sig_hasher.update(&text_bytes[sig_span.1 - 1..]);
    let computed_sig = hex_lower(&sig_hasher.finalize());
    if expected_sig != computed_sig {
        return Err(refuse(
            "meta.signature",
            &format!("{expected_sig} != {computed_sig}"),
        ));
    }

    let expected_wsha = meta
        .get("weights_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("meta.weights_sha256", "missing or not a string"))?;
    let mut w_hasher = Sha256::new();
    w_hasher.update(b"{\"tensor_sha256\":");
    w_hasher.update(&text_bytes[ts_span.0..ts_span.1]);
    w_hasher.update(b",\"tensors\":");
    w_hasher.update(&text_bytes[tensors_span.0..tensors_span.1]);
    w_hasher.update(b"}");
    let computed_wsha = hex_lower(&w_hasher.finalize());
    if expected_wsha != computed_wsha {
        return Err(refuse(
            "meta.weights_sha256",
            &format!("{expected_wsha} != {computed_wsha}"),
        ));
    }

    if verify_hashes {
        for (name, rec) in tensors {
            let expected_hex = ts_obj
                .get(name)
                .and_then(Value::as_str)
                .ok_or_else(|| refuse(&format!("meta.tensor_sha256[{name:?}]"), "not a string"))?;
            let mut hasher = Sha256::new();
            for span in rec.parts.values() {
                hasher.update(&payload[span.offset..span.offset + span.nbytes]);
            }
            let got = hex_lower(&hasher.finalize());
            if expected_hex != got {
                return Err(refuse(
                    &format!("meta.tensor_sha256[{name:?}]"),
                    &format!("{expected_hex} != {got}"),
                ));
            }
        }
    }

    Ok((computed_sig, computed_wsha))
}

pub(super) fn check_source_files(
    meta: &Map<String, Value>,
    folder: &Path,
) -> Result<BTreeMap<String, FitqSourceFile>, ModelError> {
    let mut out = BTreeMap::new();
    let Some(sf_val) = meta.get("source_files") else {
        return Ok(out);
    };
    let sf_obj = sf_val
        .as_object()
        .ok_or_else(|| refuse("meta.source_files", "not an object"))?;
    for (fname, ent_val) in sf_obj {
        let f = format!("meta.source_files[{fname:?}]");
        if fname.is_empty()
            || fname == "."
            || fname == ".."
            || fname.as_bytes().ends_with(b".fitq")
            || !fname
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            return Err(refuse(&f, "invalid plain non-.fitq filename"));
        }
        let ent = ent_val
            .as_object()
            .filter(|o| o.len() == 2)
            .ok_or_else(|| refuse(&f, "expected {bytes, sha256}"))?;
        let bytes =
            json_exact_u64(ent.get("bytes")).ok_or_else(|| refuse(&f, "bytes not integer >= 0"))?;
        let sha = ent
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_lower_hex64(s.as_bytes()))
            .ok_or_else(|| refuse(&f, "sha256 not 64 lowercase hex"))?;
        let path = folder.join(fname);
        let file_meta = fs::metadata(&path).map_err(|_| refuse(&f, "file missing in folder"))?;
        if !file_meta.is_file() || file_meta.len() != bytes {
            return Err(refuse(&f, "file missing or byte size mismatch"));
        }
        let got_sha = sha256_file(&path)?;
        if got_sha != sha {
            return Err(refuse(&f, "sha256 mismatch"));
        }
        out.insert(
            fname.clone(),
            FitqSourceFile {
                bytes,
                sha256: sha.to_owned(),
            },
        );
    }
    Ok(out)
}

pub(super) fn check_values(
    tensors: &BTreeMap<String, FitqTensorRecord>,
    payload: &[u8],
) -> Result<(), ModelError> {
    for (name, rec) in tensors {
        for pn in ["s_row", "scale"] {
            if let Some(span) = rec.parts.get(pn) {
                let raw = &payload[span.offset..span.offset + span.nbytes];
                for &c in raw.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(c);
                    if !f16_is_finite(bits) {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[{pn:?}]"),
                            "row scale not finite",
                        ));
                    }
                    if f16_is_zero(bits) {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[{pn:?}]"),
                            "row scale is zero",
                        ));
                    }
                }
            }
        }
        for pn in ["out_signs", "bits"] {
            if let Some(span) = rec.parts.get(pn) {
                let n = rec.shape[0];
                let rem = n % 32;
                if rem != 0 && span.nbytes >= 4 {
                    let tail = &payload[span.offset + span.nbytes - 4..span.offset + span.nbytes];
                    let last = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
                    if (last >> rem) != 0 {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[{pn:?}]"),
                            "non-zero unused high sign bits",
                        ));
                    }
                }
            }
        }
        if let FitqTensorKind::PackedRow { code, .. } = rec.kind {
            let (rows, cols) = (rec.shape[0], rec.shape[1]);
            let rem = cols % TRELLIS_TILE_VALUES;
            if rem > 0 {
                let rw = row_words(cols, code)?;
                let full_w = (cols / TRELLIS_TILE_VALUES) * code.tile_words();
                let span = rec
                    .parts
                    .get("streams")
                    .ok_or_else(|| refuse("packedrow", "missing streams"))?;
                let words = bytes_to_u32_vec(&payload[span.offset..span.offset + span.nbytes])?;
                for r in 0..rows {
                    let tail = &words[r * rw + full_w..(r + 1) * rw];
                    if !check_ring_pad_bits(tail, rem, code)? {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[\"streams\"]"),
                            "non-zero pad bits in packedrow tail piece",
                        ));
                    }
                }
            }
        }
        if let FitqTensorKind::Exact {
            dtype: FitqExactDType::Bool,
        } = rec.kind
            && let Some(span) = rec.parts.get("data")
            && payload[span.offset..span.offset + span.nbytes]
                .iter()
                .any(|&b| b > 1)
        {
            return Err(refuse(
                &format!("tensors[{name:?}].parts[\"data\"]"),
                "BOOL byte other than 0 or 1",
            ));
        }
    }
    Ok(())
}

fn is_lower_hex64(bytes: &[u8]) -> bool {
    bytes.len() == 64 && bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn sha256_file(path: &Path) -> Result<String, ModelError> {
    let mut file = File::open(path).map_err(|source| ModelError::ConfigIo {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

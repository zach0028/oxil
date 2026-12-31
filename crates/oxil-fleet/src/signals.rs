//! SIGINT/SIGTERM shutdown flag for the fleet supervisor.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::FleetError;

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Returns true after SIGINT or SIGTERM has been observed.
pub(crate) fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

extern "C" fn on_shutdown_signal(_signal: libc::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

/// Installs SIGINT and SIGTERM handlers that set the shutdown flag.
pub(crate) fn install() -> Result<(), FleetError> {
    SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);
    #[allow(unsafe_code)]
    let installed = unsafe {
        let handler: extern "C" fn(libc::c_int) = on_shutdown_signal;
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handler as *const () as libc::sighandler_t;
        libc::sigemptyset(&raw mut action.sa_mask);
        action.sa_flags = 0;
        libc::sigaction(libc::SIGINT, &raw const action, std::ptr::null_mut()) == 0
            && libc::sigaction(libc::SIGTERM, &raw const action, std::ptr::null_mut()) == 0
    };
    if installed {
        Ok(())
    } else {
        Err(FleetError::Message(
            "cannot install SIGINT/SIGTERM handlers".to_owned(),
        ))
    }
}

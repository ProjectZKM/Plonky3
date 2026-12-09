use alloc::vec::Vec;
use std::sync::{LazyLock, Mutex};

struct CudaGrinder {
    devices: Vec<i32>,
    min_bits: usize,
}

static GRINDER: LazyLock<Option<CudaGrinder>> = LazyLock::new(|| {
    let devices = std::env::var_os("ZKM_GPU_GRIND")?;
    let devices = devices.to_str().expect("ZKM_GPU_GRIND must be UTF-8");
    if devices.trim().is_empty() {
        return None;
    }
    let mut devices: Vec<i32> = devices
        .split(',')
        .map(|device| {
            device
                .trim()
                .parse()
                .expect("ZKM_GPU_GRIND must list CUDA device indices")
        })
        .collect();
    assert!(
        devices.iter().all(|&device| device >= 0),
        "CUDA device indices must be nonnegative"
    );
    devices.sort_unstable();
    devices.dedup();
    let min_bits = std::env::var_os("ZKM_GPU_GRIND_MIN_BITS").map_or(20, |bits| {
        bits.to_str()
            .expect("ZKM_GPU_GRIND_MIN_BITS must be UTF-8")
            .parse()
            .expect("ZKM_GPU_GRIND_MIN_BITS must be an integer")
    });
    assert!(
        (1..=56).contains(&min_bits),
        "ZKM_GPU_GRIND_MIN_BITS must be in 1..=56"
    );
    Some(CudaGrinder { devices, min_bits })
});

// Each GPU holds one transcript in CUDA constant memory.
static CUDA_SEARCH: Mutex<()> = Mutex::new(());

unsafe extern "C" {
    fn zkm_blake3_grind_min(
        pending: *const u8,
        pending_len: usize,
        bits: u32,
        candidates: u64,
        devices: *const i32,
        device_count: usize,
        witness: *mut u64,
    ) -> i32;
}

/// Find the smallest passing index for a 16-byte witness in `0..candidates`.
/// Return `None` when CUDA is disabled or the grind is below the configured threshold.
pub(crate) fn search(pending: &[u8], bits: usize, candidates: u64) -> Option<u64> {
    let grinder = GRINDER.as_ref()?;
    if bits < grinder.min_bits {
        return None;
    }

    let mut witness = candidates;
    let status = {
        let _guard = CUDA_SEARCH.lock().expect("CUDA grinding lock poisoned");
        // The input slices and output remain valid until the synchronous search returns.
        unsafe {
            zkm_blake3_grind_min(
                pending.as_ptr(),
                pending.len(),
                u32::try_from(bits).expect("the grinding width fits u32"),
                candidates,
                grinder.devices.as_ptr(),
                grinder.devices.len(),
                &mut witness,
            )
        }
    };
    assert_eq!(
        status, 0,
        "CUDA grinding failed on devices {:?} (status {status})",
        grinder.devices
    );
    assert!(
        witness < candidates,
        "the CUDA witness is outside the search range"
    );
    tracing::info!(bits, devices = ?grinder.devices, "CUDA Blake3 grind complete");
    Some(witness)
}

#[cfg(test)]
mod tests {
    use p3_blake3::Blake3;
    use p3_challenger::GrindingChallenger;

    use super::*;
    use crate::{BinaryChallenger, BinaryField128, TowerLevel};

    #[test]
    #[ignore = "requires two CUDA devices and ZKM_GPU_GRIND_MIN_BITS at most 14"]
    fn cuda_returns_the_same_minimum_witness_as_the_cpu() {
        let configured = GRINDER
            .as_ref()
            .expect("set ZKM_GPU_GRIND to two CUDA device indices");
        assert!(configured.devices.len() >= 2);
        let bits = 14;
        assert!(configured.min_bits <= bits);

        for len in [0, 48, 60, 64, 1008, 1009, 1023, 1024, 2044, 3071, 4090] {
            let pending: Vec<_> = (0..len).map(|i: usize| i.to_le_bytes()[0]).collect();
            let mut challenger =
                BinaryChallenger::<BinaryField128, _>::from_hasher(pending, Blake3);
            let expected = (0..u64::MAX)
                .map(|index| BinaryField128::from_repr(u128::from(index)))
                .find(|&witness| challenger.clone().check_witness(bits, witness))
                .expect("a passing candidate");
            assert_eq!(challenger.grind(bits), expected, "pending length {len}");
        }
    }
}

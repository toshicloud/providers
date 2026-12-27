//! A stable, non-cryptographic hash.

/// The 64-bit FNV-1a hash of `bytes`: a stable fingerprint, never a security digest.
pub(crate) fn fnv1a_u64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::fnv1a_u64;

    #[test]
    fn fnv1a_matches_its_published_vectors() {
        assert_eq!(fnv1a_u64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_u64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_u64(b"foobar"), 0x8594_4171_f739_67e8);
    }
}

use crate::binary::disasm::decode_at;
use crate::binary::pe::PeFile;

/// Whether a candidate `E9` at `va` is contradicted by the instruction stream.
///
/// A real trampoline sits on an instruction boundary. A chance `E9` byte inside
/// some other instruction's encoding does not. `.pdata` is the usual start for
/// that sweep; between functions there is often no record, so
/// [`is_inside_instruction_after_int3`] covers the `int3`-padded gap.
///
/// Returns `true` only with positive evidence of a mid-instruction hit: the sweep
/// from the enclosing function's start stepped *over* `va` without landing on it.
/// Three cases, and only the second is a rejection:
///
/// * sweep lands on `va`; real boundary, keep.
/// * sweep steps over `va`; inside another instruction, reject.
/// * no enclosing record, or the sweep hits undecodable bytes before reaching
///   `va`; no evidence either way, keep.
fn is_mid_instruction(pe: &PeFile, table: &[(u64, u64)], va: u64) -> bool {
    // Enclosing record: the last one that begins at or before `va`. The table is
    // sorted, and entries do not overlap.
    let idx = match table.binary_search_by_key(&va, |&(begin, _)| begin) {
        Ok(i) => i,
        Err(0) => return false,
        Err(i) => i - 1,
    };
    let (begin, end) = table[idx];
    if va < begin || va >= end {
        return false; // not covered by .pdata
    }
    // CV tampers with .pdata; a multi-megabyte record is not a function.
    if end.saturating_sub(begin) > 0x1_0000 {
        return false;
    }
    let mut ip = begin;
    while ip < va {
        match decode_at(pe, ip) {
            Some(i) => ip = i.next_ip(),
            // Undecodable bytes before `va`: the sweep proves nothing past here.
            None => return false,
        }
    }
    // Overshot `va`, so some instruction's encoding contains it.
    ip != va
}

/// Between functions, `.pdata` does not cover the `int3` gap. Decode from the
/// first byte after the nearest preceding `int3`: if that sweep steps over
/// `va`, the `E9` is a ModRM/immediate, not a trampoline (`sub rcx, 8` is
/// `48 83 e9 08`).
fn is_inside_instruction_after_int3(pe: &PeFile, va: u64) -> bool {
    const MAX_BACK: u64 = 0x40;
    let lo = va.saturating_sub(MAX_BACK);
    let mut ip = va;
    let mut start = None;
    while ip > lo {
        ip -= 1;
        let Some(b) = pe.read_va(ip, 1) else {
            break;
        };
        if b.first() == Some(&0xcc) {
            start = Some(ip + 1);
            break;
        }
    }
    let Some(mut cur) = start else {
        return false;
    };
    if cur == va {
        return false;
    }
    while cur < va {
        match decode_at(pe, cur) {
            Some(i) if !i.is_invalid() => {
                let n = i.next_ip();
                if n <= cur {
                    return false;
                }
                cur = n;
            }
            _ => return false,
        }
    }
    cur != va
}


/// Walk back from an interior `E9` over a native prologue to the first
/// instruction after `int3` padding. Only offsets that linearly decode to
/// the `E9` are accepted, so junk bytes between functions are not starts.
fn function_start_before(pe: &PeFile, e9: u64) -> u64 {
    const MAX_BACK: u64 = 0x100;
    let lo = e9.saturating_sub(MAX_BACK);
    let mut best = e9;
    let mut ip = e9;
    while ip > lo {
        ip -= 1;
        let Some(b) = pe.read_va(ip, 1) else {
            break;
        };
        if b.first() == Some(&0xcc) {
            break;
        }
        let mut cur = ip;
        let mut ok = true;
        while cur < e9 {
            match decode_at(pe, cur) {
                Some(i) if !i.is_invalid() => {
                    let n = i.next_ip();
                    if n <= cur {
                        ok = false;
                        break;
                    }
                    cur = n;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && cur == e9 {
            let pred = pe.read_va(ip.wrapping_sub(1), 1);
            if pred.as_deref().and_then(|x| x.first()) == Some(&0xcc) {
                best = ip;
            }
        }
    }
    best
}

pub struct VmEntry {
    /// Function start: recover from here (CV native prologue, then E9 into VM).
    pub trampoline_va: u64,
    /// The `E9` into the VM. Writeback patches this instruction, leaving any
    /// preceding prologue in place.
    pub patch_va: u64,
    /// VA inside the VM section that the trampoline jumps to.
    pub vm_entry_va: u64,
    /// Number of `int3` bytes directly following the `E9 rel32`.
    /// Zero for swallowed functions that have no `E9` of their own.
    pub int3_padding: usize,
}

/// Scan every executable section other than the VM section for entry
/// trampolines pointing into the VM section.
pub fn find_vm_entries(pe: &PeFile, vm_section: &str) -> Vec<VmEntry> {
    let Some(vm) = pe.section_by_name(vm_section) else {
        return Vec::new();
    };
    let vm_lo = pe.rva_to_va(vm.virtual_address);
    let vm_hi = vm_lo + vm.virtual_size.max(vm.raw_size) as u64;

    let table = pe.function_table();

    let mut out = Vec::new();
    for sec in &pe.sections {
        if sec.name == vm_section || !sec.is_executable() {
            continue;
        }
        let bytes = pe.section_bytes(sec);
        let base = pe.rva_to_va(sec.virtual_address);

        let mut i = 0usize;
        while i + 5 <= bytes.len() {
            if bytes[i] != 0xE9 {
                i += 1;
                continue;
            }
            let rel = i32::from_le_bytes(bytes[i + 1..i + 5].try_into().unwrap());
            let va = base + i as u64;
            let target = va.wrapping_add(5).wrapping_add(rel as i64 as u64);
            if !(vm_lo..vm_hi).contains(&target) {
                i += 1;
                continue;
            }
            // Reject chance `E9` bytes that live inside another instruction.
            if is_mid_instruction(pe, &table, va)
                || is_inside_instruction_after_int3(pe, va)
            {
                i += 1;
                continue;
            }
            let padding = if i + 5 < bytes.len() {
                bytes[i + 5..].iter().take_while(|&&b| b == 0xCC).count()
            } else {
                0
            };
            out.push(VmEntry {
                trampoline_va: va,
                patch_va: va,
                vm_entry_va: target,
                int3_padding: padding,
            });
            // Skip past the trampoline and its padding: nothing else lives there.
            i += 5 + padding.max(1);
        }
    }

    // Second pass: pdata-based discovery for "swallowed" functions.
    let tramp_set: Vec<(u64, u64, u64)> = out
        .iter()
        .map(|e| {
            (
                e.trampoline_va,
                e.trampoline_va + 5 + e.int3_padding as u64,
                e.vm_entry_va,
            )
        })
        .collect();
    let tramp_vas: std::collections::HashSet<u64> = out.iter().map(|e| e.trampoline_va).collect();

    for &(fn_begin, fn_end) in &table {
        // Already discovered as a trampoline.
        if tramp_vas.contains(&fn_begin) {
            continue;
        }
        // Skip functions in the VM section itself.
        if fn_begin >= vm_lo && fn_begin < vm_hi {
            continue;
        }
        // Body must be entirely int3 to qualify as swallowed.
        let len = fn_end.saturating_sub(fn_begin) as usize;
        if len == 0 {
            continue;
        }
        let Some(body) = pe.read_va(fn_begin, len) else {
            continue;
        };
        if body.len() != len || body.iter().any(|&b| b != 0xCC) {
            continue;
        }
        // Must be contained within one trampoline's padding region.
        let Some(&(_, _, vm_entry_va)) = tramp_set
            .iter()
            .find(|&&(ts, te, _)| ts <= fn_begin && fn_end <= te)
        else {
            continue;
        };
        out.push(VmEntry {
            trampoline_va: fn_begin,
            patch_va: fn_begin,
            vm_entry_va,
            int3_padding: 0, // no E9 of its own
        });
    }

    // CV: the E9 into the VM is often after a native prologue. Walk back to
    // the function start for recovery; `patch_va` stays on the E9.
    // Stable sort keeps the first in-function E9 as `vm_entry_va`.
    for e in &mut out {
        if e.int3_padding == 0 {
            e.trampoline_va = function_start_before(pe, e.trampoline_va);
        }
    }

    out.sort_by_key(|e| e.trampoline_va);
    out.dedup_by_key(|e| e.trampoline_va);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::pe::{PeFile, Section};

    const IMAGE_BASE: u64 = 0x180000000;
    const EXEC: u32 = crate::binary::pe_format::IMAGE_SCN_MEM_EXECUTE;

    fn pe_text_vm(text: &[u8]) -> PeFile {
        let mut data = vec![0u8; 0x600];
        data[0x200..0x200 + text.len()].copy_from_slice(text);
        // One byte in .vlizer so E9 targets into the VM interval are valid.
        data[0x400] = 0xC3;
        PeFile {
            data,
            image_base: IMAGE_BASE,
            entry_point_rva: 0x1000,
            size_of_image: 0x3000,
            sections: vec![
                Section {
                    name: ".text".into(),
                    virtual_address: 0x1000,
                    virtual_size: 0x100,
                    raw_address: 0x200,
                    raw_size: 0x100,
                    characteristics: EXEC,
                },
                Section {
                    name: ".vlizer".into(),
                    virtual_address: 0x2000,
                    virtual_size: 0x100,
                    raw_address: 0x400,
                    raw_size: 0x100,
                    characteristics: EXEC,
                },
            ],
            opt_header_offset: 0,
            section_table_offset: 0,
            file_alignment: 0x200,
            section_alignment: 0x1000,
            size_of_headers: 0x200,
            loader_bound: Vec::new(),
        }
    }

    fn e9_into_vm_at(off: usize, buf: &mut [u8]) {
        let text_va = IMAGE_BASE + 0x1000 + off as u64;
        let vm = IMAGE_BASE + 0x2000;
        let rel = (vm as i64 - (text_va as i64 + 5)) as i32;
        buf[off] = 0xE9;
        buf[off + 1..off + 5].copy_from_slice(&rel.to_le_bytes());
    }

    #[test]
    fn a_real_e9_after_int3_is_kept() {
        let mut text = vec![0xCCu8; 0x20];
        e9_into_vm_at(1, &mut text);
        let pe = pe_text_vm(&text);
        let entries = find_vm_entries(&pe, ".vlizer");
        assert_eq!(entries.len(), 1, "got {} entries", entries.len());
        assert_eq!(entries[0].patch_va, IMAGE_BASE + 0x1001);
    }

    #[test]
    fn e9_byte_inside_sub_rcx_8_after_int3_is_dropped() {
        // cc 48 83 e9 08 e9 03 00 00 00  — RoleViewImpl 0x180001e74 shape.
        // The E9 at +3 is ModRM of `sub rcx, 8`, not a trampoline. Craft rel32
        // so that accidental decode still lands in .vlizer.
        let mut text = vec![0xCCu8; 0x20];
        text[1..5].copy_from_slice(&[0x48, 0x83, 0xE9, 0x08]);
        e9_into_vm_at(3, &mut text);
        let pe = pe_text_vm(&text);
        let entries = find_vm_entries(&pe, ".vlizer");
        assert!(
            entries.iter().all(|e| e.patch_va != IMAGE_BASE + 0x1003),
            "ModRM E9 kept"
        );
    }
}


use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::BF16),
            other => bail!("unsupported GGML tensor dtype: {other}"),
        }
    }

    pub fn row_bytes(self, ne0: usize) -> Result<usize> {
        match self {
            Self::F32 => Ok(ne0 * 4),
            Self::F16 | Self::BF16 => Ok(ne0 * 2),
            Self::Q8_0 => {
                if ne0 % 32 != 0 {
                    bail!("Q8_0 ne0 ({ne0}) is not a multiple of 32");
                }
                Ok((ne0 / 32) * 34)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(MetadataArray),
}

#[derive(Debug, Clone)]
pub enum MetadataArray {
    Strings(Vec<String>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    F32(Vec<f32>),
    Other,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    pub offset: usize,
    pub nbytes: usize,
}

pub struct GgufFile {
    mmap: Mmap,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("GGUF cursor overflow"))?;
        if end > self.data.len() {
            bail!("unexpected EOF reading GGUF at offset {}", self.pos);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_value(&mut self, vt: u32) -> Result<()> {
        match vt {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4 | 5 | 6 => {
                self.take(4)?;
            }
            10 | 11 | 12 => {
                self.take(8)?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                self.take(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            other => bail!("unknown GGUF metadata value type: {other}"),
        }
        Ok(())
    }

    fn read_value(&mut self, vt: u32) -> Result<MetadataValue> {
        Ok(match vt {
            0 => MetadataValue::U8(self.read_u8()?),
            1 => MetadataValue::I8(self.read_i8()?),
            2 => MetadataValue::U16(self.read_u16()?),
            3 => MetadataValue::I16(self.read_i16()?),
            4 => MetadataValue::U32(self.read_u32()?),
            5 => MetadataValue::I32(self.read_i32()?),
            6 => MetadataValue::F32(self.read_f32()?),
            7 => MetadataValue::Bool(self.read_u8()? != 0),
            8 => MetadataValue::String(self.read_string()?),
            10 => MetadataValue::U64(self.read_u64()?),
            11 => MetadataValue::I64(self.read_i64()?),
            12 => MetadataValue::F64(self.read_f64()?),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                let arr = match elem_type {
                    8 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_string()?);
                        }
                        MetadataArray::Strings(v)
                    }
                    5 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_i32()?);
                        }
                        MetadataArray::I32(v)
                    }
                    4 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u32()?);
                        }
                        MetadataArray::U32(v)
                    }
                    6 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_f32()?);
                        }
                        MetadataArray::F32(v)
                    }
                    other => {
                        for _ in 0..count {
                            self.skip_value(other)?;
                        }
                        MetadataArray::Other
                    }
                };
                MetadataValue::Array(arr)
            }
            other => bail!("unknown GGUF metadata value type: {other}"),
        })
    }
}

fn align_up(offset: usize, alignment: usize) -> usize {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap GGUF file {}", path.display()))?;

        let mut cur = Cursor::new(&mmap);
        let magic = cur.take(4)?;
        if magic != b"GGUF" {
            bail!("invalid GGUF magic in {}: {:?}", path.display(), magic);
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            bail!("unsupported GGUF version {version} in {}", path.display());
        }
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_string()?;
            let vt = cur.read_u32()?;
            let val = cur.read_value(vt)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()? as usize);
            }
            let dtype_raw = cur.read_u32()?;
            let offset = cur.read_u64()? as usize;
            let dtype = GgmlType::from_u32(dtype_raw)
                .with_context(|| format!("tensor '{name}' in {}", path.display()))?;
            let ne0 = dims.first().copied().unwrap_or(1);
            let n_rows = dims.iter().skip(1).copied().product::<usize>().max(1);
            let nbytes = dtype.row_bytes(ne0)? * n_rows;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                    nbytes,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| match v {
                MetadataValue::U32(x) => Some(*x as usize),
                MetadataValue::I32(x) => Some(*x as usize),
                MetadataValue::U64(x) => Some(*x as usize),
                _ => None,
            })
            .unwrap_or(32);

        let data_offset = align_up(cur.pos, alignment);
        Ok(Self {
            mmap,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn get_u32(&self, key: &str) -> Result<u32> {
        match self.metadata.get(key) {
            Some(MetadataValue::U32(v)) => Ok(*v),
            Some(MetadataValue::I32(v)) if *v >= 0 => Ok(*v as u32),
            Some(MetadataValue::U64(v)) => Ok(*v as u32),
            Some(other) => bail!("metadata '{key}' expected u32, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn get_i32(&self, key: &str) -> Result<i32> {
        match self.metadata.get(key) {
            Some(MetadataValue::I32(v)) => Ok(*v),
            Some(MetadataValue::U32(v)) => Ok(*v as i32),
            Some(other) => bail!("metadata '{key}' expected i32, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        match self.metadata.get(key) {
            Some(MetadataValue::F32(v)) => Ok(*v),
            Some(MetadataValue::F64(v)) => Ok(*v as f32),
            Some(other) => bail!("metadata '{key}' expected f32, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn get_bool(&self, key: &str) -> Result<bool> {
        match self.metadata.get(key) {
            Some(MetadataValue::Bool(v)) => Ok(*v),
            Some(other) => bail!("metadata '{key}' expected bool, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn get_str(&self, key: &str) -> Result<&str> {
        match self.metadata.get(key) {
            Some(MetadataValue::String(s)) => Ok(s.as_str()),
            Some(other) => bail!("metadata '{key}' expected string, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn get_str_array(&self, key: &str) -> Result<&[String]> {
        match self.metadata.get(key) {
            Some(MetadataValue::Array(MetadataArray::Strings(v))) => Ok(v.as_slice()),
            Some(other) => bail!("metadata '{key}' expected string array, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn get_i32_array(&self, key: &str) -> Result<Vec<i32>> {
        match self.metadata.get(key) {
            Some(MetadataValue::Array(MetadataArray::I32(v))) => Ok(v.clone()),
            Some(MetadataValue::Array(MetadataArray::U32(v))) => {
                Ok(v.iter().map(|&x| x as i32).collect())
            }
            Some(other) => bail!("metadata '{key}' expected i32/u32 array, got {other:?}"),
            None => bail!("missing GGUF metadata key '{key}'"),
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in GGUF"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let start = self.data_offset + info.offset;
        let end = start + info.nbytes;
        if end > self.mmap.len() {
            bail!(
                "tensor '{name}' exceeds mmap length ({end} > {})",
                self.mmap.len()
            );
        }
        Ok(&self.mmap[start..end])
    }

    pub fn tensor_to_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)?;
        let bytes = self.tensor_bytes(name)?;
        let n_elems: usize = info.dims.iter().copied().product();
        let mut out = vec![0.0f32; n_elems];
        dequant_slice_to_f32(info.dtype, bytes, &mut out)?;
        Ok(out)
    }

    pub fn tensor_to_f16_vec(&self, name: &str) -> Result<Vec<f16>> {
        let info = self.tensor_info(name)?;
        let bytes = self.tensor_bytes(name)?;
        let n_elems: usize = info.dims.iter().copied().product();
        match info.dtype {
            GgmlType::F16 => {
                let mut out = vec![f16::ZERO; n_elems];
                for (i, dst) in out.iter_mut().enumerate() {
                    let b = [bytes[i * 2], bytes[i * 2 + 1]];
                    *dst = f16::from_le_bytes(b);
                }
                Ok(out)
            }
            GgmlType::F32 => {
                let mut out = vec![f16::ZERO; n_elems];
                for (i, dst) in out.iter_mut().enumerate() {
                    let b = [
                        bytes[i * 4],
                        bytes[i * 4 + 1],
                        bytes[i * 4 + 2],
                        bytes[i * 4 + 3],
                    ];
                    *dst = f16::from_f32(f32::from_le_bytes(b));
                }
                Ok(out)
            }
            other => {
                let mut tmp = vec![0.0f32; n_elems];
                dequant_slice_to_f32(other, bytes, &mut tmp)?;
                Ok(tmp.into_iter().map(f16::from_f32).collect())
            }
        }
    }

    pub fn dequant_row_f32(&self, name: &str, row_idx: usize, dst: &mut [f32]) -> Result<()> {
        let info = self.tensor_info(name)?;
        let ne0 = info.dims[0];
        let nrows = info.dims.get(1).copied().unwrap_or(1);
        if dst.len() != ne0 {
            bail!(
                "dequant_row_f32 '{name}': dst len {} != ne0 {ne0}",
                dst.len()
            );
        }
        if row_idx >= nrows {
            bail!("dequant_row_f32 '{name}': row {row_idx} >= nrows {nrows}");
        }
        let row_bytes = info.dtype.row_bytes(ne0)?;
        let all = self.tensor_bytes(name)?;
        let start = row_idx * row_bytes;
        dequant_slice_to_f32(info.dtype, &all[start..start + row_bytes], dst)
    }
}

pub fn dequant_slice_to_f32(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        GgmlType::F32 => {
            if src.len() != dst.len() * 4 {
                bail!("F32 byte mismatch: {} vs {}", src.len(), dst.len() * 4);
            }
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes(chunk.try_into()?);
            }
        }
        GgmlType::F16 => {
            if src.len() != dst.len() * 2 {
                bail!("F16 byte mismatch: {} vs {}", src.len(), dst.len() * 2);
            }
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16::from_le_bytes(chunk.try_into()?).to_f32();
            }
        }
        GgmlType::BF16 => {
            if src.len() != dst.len() * 2 {
                bail!("BF16 byte mismatch: {} vs {}", src.len(), dst.len() * 2);
            }
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = bf16::from_le_bytes(chunk.try_into()?).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            if dst.len() % 32 != 0 {
                bail!("Q8_0 dst len {} not multiple of 32", dst.len());
            }
            let nb = dst.len() / 32;
            if src.len() != nb * 34 {
                bail!("Q8_0 byte mismatch: {} vs {}", src.len(), nb * 34);
            }
            for b in 0..nb {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let out = &mut dst[b * 32..(b + 1) * 32];
                for i in 0..32 {
                    out[i] = d * (blk[2 + i] as i8 as f32);
                }
            }
        }
    }
    Ok(())
}

/// Compact CPU-side tables retained after dropping the full talker GGUF mmap.
/// Maps only `talker.text_embd.weight` via a page-aligned sub-range mmap and copies
/// `talker.codec_embd.weight` (~3 MB) so all ~700+ MB of transformer pages can be unmapped.
pub struct TalkerCpuTables {
    text_mmap: Mmap,
    text_rel_offset: usize,
    text_ne0: usize,
    text_nrows: usize,
    text_dtype: GgmlType,
    codec_bytes: Vec<u8>,
    codec_ne0: usize,
    codec_nrows: usize,
    codec_dtype: GgmlType,
}

impl TalkerCpuTables {
    pub fn from_gguf(path: impl AsRef<Path>, gf: &GgufFile) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open GGUF file {}", path.display()))?;

        let ti = gf.tensor_info("talker.text_embd.weight")?;
        let text_ne0 = ti.dims[0];
        let text_nrows = ti.dims.get(1).copied().unwrap_or(1);
        let text_dtype = ti.dtype;
        let abs_start = gf.data_offset + ti.offset;
        // 64 KiB alignment is safe across 4 KiB, 16 KiB, and 64 KiB OS page sizes.
        const PAGE_ALIGN: usize = 65_536;
        let aligned_start = abs_start & !(PAGE_ALIGN - 1);
        let text_rel_offset = abs_start - aligned_start;
        let mapped_len = text_rel_offset + ti.nbytes;
        let text_mmap = unsafe {
            MmapOptions::new()
                .offset(aligned_start as u64)
                .len(mapped_len)
                .map(&file)
                .with_context(|| format!("failed to sub-mmap text_embd in {}", path.display()))?
        };

        let ci = gf.tensor_info("talker.codec_embd.weight")?;
        let codec_ne0 = ci.dims[0];
        let codec_nrows = ci.dims.get(1).copied().unwrap_or(1);
        let codec_dtype = ci.dtype;
        let codec_bytes = gf.tensor_bytes("talker.codec_embd.weight")?.to_vec();

        Ok(Self {
            text_mmap,
            text_rel_offset,
            text_ne0,
            text_nrows,
            text_dtype,
            codec_bytes,
            codec_ne0,
            codec_nrows,
            codec_dtype,
        })
    }

    pub fn dequant_text_row(&self, row_idx: usize, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.text_ne0 {
            bail!(
                "dequant_text_row: dst len {} != ne0 {}",
                dst.len(),
                self.text_ne0
            );
        }
        if row_idx >= self.text_nrows {
            bail!(
                "dequant_text_row: row {row_idx} >= nrows {}",
                self.text_nrows
            );
        }
        let rb = self.text_dtype.row_bytes(self.text_ne0)?;
        let start = self.text_rel_offset + row_idx * rb;
        dequant_slice_to_f32(self.text_dtype, &self.text_mmap[start..start + rb], dst)
    }

    pub fn dequant_codec_row(&self, row_idx: usize, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.codec_ne0 {
            bail!(
                "dequant_codec_row: dst len {} != ne0 {}",
                dst.len(),
                self.codec_ne0
            );
        }
        if row_idx >= self.codec_nrows {
            bail!(
                "dequant_codec_row: row {row_idx} >= nrows {}",
                self.codec_nrows
            );
        }
        let rb = self.codec_dtype.row_bytes(self.codec_ne0)?;
        let start = row_idx * rb;
        dequant_slice_to_f32(self.codec_dtype, &self.codec_bytes[start..start + rb], dst)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufKind {
    Talker {
        model_size: String,
        model_type: String,
    },
    Codec,
    Other(String),
}

impl GgufKind {
    pub fn short_label(&self) -> String {
        match self {
            Self::Talker {
                model_size,
                model_type,
            } => {
                let mut parts = vec!["Talker".to_string()];
                if !model_size.is_empty() {
                    parts.push(model_size.clone());
                }
                if !model_type.is_empty() {
                    parts.push(model_type.clone());
                }
                parts.join(" ")
            }
            Self::Codec => "Codec".to_string(),
            Self::Other(arch) if arch.is_empty() => "Other".to_string(),
            Self::Other(arch) => format!("Other:{arch}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiscoveredGguf {
    pub path: PathBuf,
    pub kind: GgufKind,
    pub size_bytes: u64,
}

fn inspect_gguf_bytes(data: &[u8], display_name: &str) -> Result<GgufKind> {
    let mut cur = Cursor::new(data);
    let magic = cur.take(4)?;
    if magic != b"GGUF" {
        bail!("invalid GGUF magic in {display_name}: {magic:?}");
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version} in {display_name}");
    }
    let _n_tensors = cur.read_u64()?;
    let n_kv = cur.read_u64()? as usize;

    let mut metadata = HashMap::with_capacity(n_kv.min(256));
    for _ in 0..n_kv {
        let key = cur.read_string()?;
        let vt = cur.read_u32()?;
        let val = cur.read_value(vt)?;
        // Keep only the metadata keys we need for classification.
        if matches!(
            key.as_str(),
            "general.architecture"
                | "qwen3-tts.model_size"
                | "qwen3-tts.model_type"
                | "qwen3-tts-tokenizer.decoder.num_quantizers"
        ) {
            metadata.insert(key, val);
        }
    }

    let arch = match metadata.get("general.architecture") {
        Some(MetadataValue::String(s)) => s.as_str(),
        _ => "",
    };

    if arch == "qwen3-tts" {
        let model_size = match metadata.get("qwen3-tts.model_size") {
            Some(MetadataValue::String(s)) => s.clone(),
            _ => String::new(),
        };
        let model_type = match metadata.get("qwen3-tts.model_type") {
            Some(MetadataValue::String(s)) => s.clone(),
            _ => String::new(),
        };
        Ok(GgufKind::Talker {
            model_size,
            model_type,
        })
    } else if arch == "qwen3-tts-tokenizer"
        || metadata.contains_key("qwen3-tts-tokenizer.decoder.num_quantizers")
    {
        Ok(GgufKind::Codec)
    } else {
        Ok(GgufKind::Other(arch.to_string()))
    }
}

/// Inspect ONLY GGUF header + metadata KV (skipping tensor table) to classify model files quickly
/// without failing on unsupported quantization dtypes from unrelated models in the same directory.
pub fn inspect_gguf_kind(path: impl AsRef<Path>) -> Result<GgufKind> {
    let path = path.as_ref();
    let file = File::open(path)
        .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file) }
        .with_context(|| format!("failed to mmap GGUF file {}", path.display()))?;
    inspect_gguf_bytes(&mmap, &path.display().to_string())
}

/// Scan a directory (non-recursively) for `.gguf` files, sorted Talker -> Codec -> Other.
pub fn scan_gguf_dir(dir: impl AsRef<Path>) -> Vec<DiscoveredGguf> {
    let dir = dir.as_ref();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let Ok(kind) = inspect_gguf_kind(&path) else {
            continue;
        };
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        out.push(DiscoveredGguf {
            path,
            kind,
            size_bytes,
        });
    }
    out.sort_by(|a, b| {
        let rank = |k: &GgufKind| match k {
            GgufKind::Talker { .. } => 0u8,
            GgufKind::Codec => 1u8,
            GgufKind::Other(_) => 2u8,
        };
        rank(&a.kind)
            .cmp(&rank(&b.kind))
            .then_with(|| a.path.file_name().cmp(&b.path.file_name()))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_fake_gguf(kvs: &[(&str, MetadataValue)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        // Deliberately claim 999 tensors with NO tensor table to ensure metadata-only parsing.
        buf.extend_from_slice(&999u64.to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            push_str(&mut buf, k);
            match v {
                MetadataValue::String(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, s);
                }
                MetadataValue::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        buf
    }

    #[test]
    fn inspect_gguf_classifies_without_tensor_table() {
        let talker = build_fake_gguf(&[
            ("general.architecture", MetadataValue::String("qwen3-tts".into())),
            ("qwen3-tts.model_size", MetadataValue::String("0.6b".into())),
            ("qwen3-tts.model_type", MetadataValue::String("base".into())),
        ]);
        assert_eq!(
            inspect_gguf_bytes(&talker, "talker.gguf").unwrap(),
            GgufKind::Talker {
                model_size: "0.6b".into(),
                model_type: "base".into(),
            }
        );

        let codec_by_arch = build_fake_gguf(&[(
            "general.architecture",
            MetadataValue::String("qwen3-tts-tokenizer".into()),
        )]);
        assert_eq!(
            inspect_gguf_bytes(&codec_by_arch, "codec.gguf").unwrap(),
            GgufKind::Codec
        );

        let codec_by_key = build_fake_gguf(&[
            ("general.architecture", MetadataValue::String("custom".into())),
            (
                "qwen3-tts-tokenizer.decoder.num_quantizers",
                MetadataValue::U32(16),
            ),
        ]);
        assert_eq!(
            inspect_gguf_bytes(&codec_by_key, "codec2.gguf").unwrap(),
            GgufKind::Codec
        );

        let other = build_fake_gguf(&[(
            "general.architecture",
            MetadataValue::String("llama".into()),
        )]);
        assert_eq!(
            inspect_gguf_bytes(&other, "llama.gguf").unwrap(),
            GgufKind::Other("llama".into())
        );
    }
}

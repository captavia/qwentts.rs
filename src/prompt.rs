use crate::bpe::BpeTokenizer;
use crate::cuda::ops;
use crate::cuda::{CudaRuntime, Q8SoaMatrix};
use crate::gguf::GgufFile;
use crate::model::talker::TalkerModel;
use anyhow::{bail, Result};

pub struct PromptOutput {
    pub input_embed: Vec<f32>,
    pub t_ctx: usize,
    pub hidden: usize,
    pub trailing_text_hidden: Vec<f32>,
    pub t_trailing: usize,
    pub tts_pad_embed: Vec<f32>,
    pub prompt_ids: Vec<i32>,
    pub n_text: usize,
}

fn project_text_ids(
    rt: &mut CudaRuntime,
    gf: &GgufFile,
    talker: &TalkerModel,
    ids: &[i32],
) -> Result<Vec<f32>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let th = talker.text_hidden_size;
    let mut rows = vec![0.0f32; ids.len() * th];
    for (i, &id) in ids.iter().enumerate() {
        gf.dequant_row_f32("talker.text_embd.weight", id as usize, &mut rows[i * th..(i + 1) * th])?;
    }
    talker.project_text_rows(rt, &rows, ids.len())
}

fn sum_ref_codes_gpu(
    rt: &CudaRuntime,
    talker_codec_embd: &Q8SoaMatrix,
    cp_codec_embds: &[Q8SoaMatrix],
    ref_codes_kt: &[i32],
    ref_t: usize,
    num_code_groups: usize,
) -> Result<Vec<f32>> {
    ops::sum_ref_codes_batch(
        rt,
        talker_codec_embd,
        cp_codec_embds,
        ref_codes_kt,
        ref_t,
        num_code_groups,
    )
}

fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_prompt(
    rt: &mut CudaRuntime,
    talker_gf: &GgufFile,
    talker: &TalkerModel,
    cp_codec_embds: &[Q8SoaMatrix],
    tok: &BpeTokenizer,
    utterance_text: &str,
    language: &str,
    instruct_text: &str,
    speaker_name: &str,
    ref_spk_emb: Option<&[f32]>,
    ref_text: &str,
    ref_codes: Option<(&[i32], usize)>,
) -> Result<PromptOutput> {
    let hidden = talker.hidden_size;

    if !speaker_name.is_empty() && ref_spk_emb.is_some() {
        bail!("speaker and ref_spk_emb are mutually exclusive");
    }
    let icl = !ref_text.is_empty() && ref_codes.is_some();
    if icl && ref_spk_emb.is_none() {
        bail!("ICL mode requires ref_spk_emb");
    }

    let full_text = format!("<|im_start|>assistant\n{utterance_text}<|im_end|>\n<|im_start|>assistant\n");
    let ids = tok.encode(&full_text, false);
    if ids.len() < 8 {
        bail!("tokenized prompt too short ({} tokens)", ids.len());
    }
    let n_text = ids.len() - 8;
    if n_text == 0 {
        bail!("empty utterance text in prompt");
    }

    // Resolve language
    let lang_lc = language.to_lowercase();
    let mut language_id: i32 = -1;
    if lang_lc != "auto" {
        if let Some(entry) = talker.languages.iter().find(|e| e.name == lang_lc) {
            language_id = entry.id;
        } else {
            bail!("unknown language '{language}'");
        }
    }

    // Resolve speaker (CustomVoice)
    let mut speaker_id: i32 = -1;
    if !speaker_name.is_empty() {
        let spk_lc = speaker_name.to_lowercase();
        let Some(found) = talker.speakers.iter().find(|e| e.name == spk_lc) else {
            bail!("unknown speaker '{speaker_name}'");
        };
        speaker_id = found.id;
        if !found.dialect.is_empty() && (lang_lc == "chinese" || lang_lc == "auto") {
            if let Some(entry) = talker.languages.iter().find(|e| e.name == found.dialect) {
                language_id = entry.id;
            } else {
                bail!("dialect '{}' not in language table", found.dialect);
            }
        }
    }

    // Use cached special embeddings when warmed up at load time.
    let owned_cache;
    let pc = if let Some(ref c) = talker.prompt_cache {
        c
    } else {
        let special_proj = project_text_ids(
            rt,
            talker_gf,
            talker,
            &[
                talker.text_specials.tts_bos_id,
                talker.text_specials.tts_eos_id,
                talker.text_specials.tts_pad_id,
            ],
        )?;
        let mut c_pad = vec![0.0f32; hidden];
        let mut c_bos = vec![0.0f32; hidden];
        talker_gf.dequant_row_f32(
            "talker.codec_embd.weight",
            talker.codec_specials.pad_id as usize,
            &mut c_pad,
        )?;
        talker_gf.dequant_row_f32(
            "talker.codec_embd.weight",
            talker.codec_specials.bos_id as usize,
            &mut c_bos,
        )?;
        owned_cache = crate::model::talker::PromptCache {
            tts_bos_emb: special_proj[0..hidden].to_vec(),
            tts_eos_emb: special_proj[hidden..2 * hidden].to_vec(),
            tts_pad_emb: special_proj[2 * hidden..3 * hidden].to_vec(),
            codec_pad_emb: c_pad,
            codec_bos_emb: c_bos,
        };
        &owned_cache
    };
    let tts_bos_emb = pc.tts_bos_emb.as_slice();
    let tts_eos_emb = pc.tts_eos_emb.as_slice();
    let tts_pad_emb = pc.tts_pad_emb.clone();
    let codec_pad_emb = pc.codec_pad_emb.as_slice();
    let codec_bos_emb = pc.codec_bos_emb.as_slice();

    // Codec prefill list
    let mut codec_prefill = if language_id < 0 {
        vec![
            talker.codec_specials.nothink_id,
            talker.codec_specials.think_bos_id,
            talker.codec_specials.think_eos_id,
        ]
    } else {
        vec![
            talker.codec_specials.think_id,
            talker.codec_specials.think_bos_id,
            language_id,
            talker.codec_specials.think_eos_id,
        ]
    };
    if speaker_id >= 0 {
        codec_prefill.push(speaker_id);
    } else if ref_spk_emb.is_some() {
        codec_prefill.push(-2);
    }
    let mut codec_left = codec_prefill;
    codec_left.push(talker.codec_specials.pad_id);

    // Optional instruct
    let instruct_ids = if !instruct_text.is_empty() {
        let wrapped = format!("<|im_start|>user\n{instruct_text}<|im_end|>\n");
        tok.encode(&wrapped, false)
    } else {
        Vec::new()
    };

    // Optional ICL ref_text
    let ref_ids = if icl {
        let ref_full = format!("<|im_start|>assistant\n{ref_text}<|im_end|>\n<|im_start|>assistant\n");
        let r = tok.encode(&ref_full, false);
        if r.len() < 8 {
            bail!("ref_text tokenized too short ({} tokens)", r.len());
        }
        r
    } else {
        Vec::new()
    };
    let n_ref_text = if icl { ref_ids.len() - 8 } else { 0 };
    if icl && n_ref_text == 0 {
        bail!("empty ref_text body");
    }

    let head_len = instruct_ids.len() + 3;
    let codec_left_len = codec_left.len();

    let (t_ctx, mut input_embed, trailing_text_hidden, t_trailing);

    if !icl {
        t_ctx = head_len + codec_left_len + n_text + 2;
        input_embed = vec![0.0f32; t_ctx * hidden];

        // head: instruct_ids + ids[0..3]
        let mut head_ids = Vec::with_capacity(head_len);
        head_ids.extend_from_slice(&instruct_ids);
        head_ids.extend_from_slice(&ids[0..3]);
        let head_emb = project_text_ids(rt, talker_gf, talker, &head_ids)?;
        input_embed[0..head_len * hidden].copy_from_slice(&head_emb);

        let mut row = head_len;
        let mut ce = vec![0.0f32; hidden];
        for (i, &cid) in codec_left.iter().enumerate() {
            let dst = &mut input_embed[row * hidden..(row + 1) * hidden];
            if i == codec_left_len - 1 {
                dst.copy_from_slice(tts_bos_emb);
            } else {
                dst.copy_from_slice(&tts_pad_emb);
            }
            if cid == -2 {
                add_in_place(dst, ref_spk_emb.unwrap());
            } else {
                talker_gf.dequant_row_f32("talker.codec_embd.weight", cid as usize, &mut ce)?;
                add_in_place(dst, &ce);
            }
            row += 1;
        }

        // Utterance text + codec_pad
        let text_emb = project_text_ids(rt, talker_gf, talker, &ids[3..3 + n_text])?;
        for i in 0..n_text {
            let dst = &mut input_embed[row * hidden..(row + 1) * hidden];
            dst.copy_from_slice(&text_emb[i * hidden..(i + 1) * hidden]);
            add_in_place(dst, &codec_pad_emb);
            row += 1;
        }

        // tts_eos + codec_pad
        {
            let dst = &mut input_embed[row * hidden..(row + 1) * hidden];
            dst.copy_from_slice(tts_eos_emb);
            add_in_place(dst, &codec_pad_emb);
            row += 1;
        }

        // tts_pad + codec_bos
        {
            let dst = &mut input_embed[row * hidden..(row + 1) * hidden];
            dst.copy_from_slice(&tts_pad_emb);
            add_in_place(dst, &codec_bos_emb);
            row += 1;
        }
        debug_assert_eq!(row, t_ctx);

        t_trailing = 1;
        trailing_text_hidden = tts_pad_emb.clone();
    } else {
        let (ref_codes_kt, ref_t) = ref_codes.unwrap();
        let t_icl = 1 + ref_t;
        let text_lens_icl = n_ref_text + n_text + 1;
        t_ctx = head_len + codec_left_len + t_icl;
        input_embed = vec![0.0f32; t_ctx * hidden];

        let mut head_ids = Vec::with_capacity(head_len);
        head_ids.extend_from_slice(&instruct_ids);
        head_ids.extend_from_slice(&ids[0..3]);
        let head_emb = project_text_ids(rt, talker_gf, talker, &head_ids)?;
        input_embed[0..head_len * hidden].copy_from_slice(&head_emb);

        let mut row = head_len;
        let mut ce = vec![0.0f32; hidden];
        for (i, &cid) in codec_left.iter().enumerate() {
            let dst = &mut input_embed[row * hidden..(row + 1) * hidden];
            if i == codec_left_len - 1 {
                dst.copy_from_slice(tts_bos_emb);
            } else {
                dst.copy_from_slice(&tts_pad_emb);
            }
            if cid == -2 {
                add_in_place(dst, ref_spk_emb.unwrap());
            } else {
                talker_gf.dequant_row_f32("talker.codec_embd.weight", cid as usize, &mut ce)?;
                add_in_place(dst, &ce);
            }
            row += 1;
        }

        // Codec stream: [codec_bos, sum_k emb_k(ref_codes[k, t])]
        let mut codec_stream = vec![0.0f32; t_icl * hidden];
        codec_stream[0..hidden].copy_from_slice(&codec_bos_emb);
        let ref_emb = sum_ref_codes_gpu(
            rt,
            &talker.codec_embd,
            cp_codec_embds,
            ref_codes_kt,
            ref_t,
            talker.num_code_groups,
        )?;
        codec_stream[hidden..].copy_from_slice(&ref_emb);

        // Text stream: [ref_text, utt_text, tts_eos]
        let mut text_ids = Vec::with_capacity(n_ref_text + n_text);
        text_ids.extend_from_slice(&ref_ids[3..3 + n_ref_text]);
        text_ids.extend_from_slice(&ids[3..3 + n_text]);
        let mut text_stream = project_text_ids(rt, talker_gf, talker, &text_ids)?;
        text_stream.extend_from_slice(tts_eos_emb);
        debug_assert_eq!(text_stream.len(), text_lens_icl * hidden);

        if text_lens_icl >= t_icl {
            for i in 0..t_icl {
                let dst = &mut input_embed[(row + i) * hidden..(row + i + 1) * hidden];
                dst.copy_from_slice(&text_stream[i * hidden..(i + 1) * hidden]);
                add_in_place(dst, &codec_stream[i * hidden..(i + 1) * hidden]);
            }
            let leftover = text_lens_icl - t_icl;
            if leftover > 0 {
                t_trailing = leftover;
                trailing_text_hidden = text_stream[t_icl * hidden..].to_vec();
            } else {
                t_trailing = 1;
                trailing_text_hidden = tts_pad_emb.clone();
            }
        } else {
            for i in 0..t_icl {
                let dst = &mut input_embed[(row + i) * hidden..(row + i + 1) * hidden];
                if i < text_lens_icl {
                    dst.copy_from_slice(&text_stream[i * hidden..(i + 1) * hidden]);
                } else {
                    dst.copy_from_slice(&tts_pad_emb);
                }
                add_in_place(dst, &codec_stream[i * hidden..(i + 1) * hidden]);
            }
            t_trailing = 1;
            trailing_text_hidden = tts_pad_emb.clone();
        }
        row += t_icl;
        debug_assert_eq!(row, t_ctx);
    }

    Ok(PromptOutput {
        input_embed,
        t_ctx,
        hidden,
        trailing_text_hidden,
        t_trailing,
        tts_pad_embed: tts_pad_emb,
        prompt_ids: ids,
        n_text,
    })
}

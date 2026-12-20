use anyhow::{ensure, Result};
use nexus_npu::{Runtime, Task};
use serde_json::json;
fn main() -> Result<()> {
    let root =
        std::path::PathBuf::from(std::env::args_os().nth(1).expect("Pass fixture directory"));
    let rt = Runtime::default();
    println!("{}", rt.probe()?);
    let mut emb = rt.load(
        root.join("bge-base-en-v1.5-int8-ov"),
        Task::Embedding,
        "NPU",
    )?;
    let v = emb.embed(&["hello", "goodbye"])?;
    ensure!(v.len() == 2 && v[0].len() == 768 && v[0] != v[1]);
    println!("Embedding OK {}", emb.info);
    let mut y = rt.load(root.join("yolov8n.onnx"), Task::Detect, "NPU")?;
    let pred = y.detect(&std::fs::read(root.join("bus.jpg"))?)?;
    println!("{pred}");
    ensure!(pred.to_string().contains("bus"));
    y.unload();
    ensure!(emb.embed(&["hello"])?[0].len() == 768);
    emb.unload();
    let mut w = rt.load(root.join("whisper-base-fp16-ov"), Task::Whisper, "NPU")?;
    let s = w.transcribe(&std::fs::read(root.join("jfk.wav"))?)?;
    println!("{s}");
    ensure!(s.to_lowercase().contains("country"));
    w.unload();
    let mut llm = rt.load(
        root.join("LFM2.5-1.2B-Instruct-int4-gq-ov"),
        Task::Chat,
        "NPU",
    )?;
    let r =
        llm.infer(json!({"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":48}))?;
    println!("{r}");
    ensure!(r["text"].as_str().unwrap().contains('4'));
    ensure!(llm.generate("What is 2+2?", 48)?.contains('4'));
    llm.unload();
    println!("All fixture checks passed");
    Ok(())
}

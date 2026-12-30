"""Ingest a 3-page scanned TIFF with the real MinerU and list the text that reached LightRAG."""
import asyncio, json, os, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from lightrag.utils import EmbeddingFunc
from raganything import RAGAnything, RAGAnythingConfig

TEXT = ["Lease agreement between Alder and Birch", "Monthly rent is 1450 euros", "Notice period is ninety days"]

def make_tiff(path):
    font = ImageFont.load_default(size=44)
    pages = []
    for text in TEXT:
        page = Image.new("1", (1654, 2339), 1)
        ImageDraw.Draw(page).text((160, 300), text, fill=0, font=font)
        ImageDraw.Draw(page).text((160, 420), "This line is the same on every page of the scan.", fill=0, font=font)
        pages.append(page)
    pages[0].save(path, save_all=True, append_images=pages[1:], compression="group4", dpi=(200, 200))

async def embed(texts):
    return np.random.rand(len(texts), 8).astype("float32")

async def llm(*args, **kwargs):
    return "<|COMPLETE|>"

if os.environ.get("FAKE"):
    import pypdfium2
    from raganything.parser import MineruParser
    def run(cls, input_path, output_dir, method="auto", **kw):
        f = Path(input_path); n = len(pypdfium2.PdfDocument(str(f))) if f.suffix == ".pdf" else 1
        d = Path(output_dir) / f.stem / method; d.mkdir(parents=True, exist_ok=True)
        (d / f"{f.stem}_content_list.json").write_text(json.dumps([{"type": "text", "text": TEXT[i], "page_idx": i} for i in range(n)]))
    MineruParser._run_mineru_command = classmethod(run)
    MineruParser.check_installation = lambda self: True

async def main():
    work = Path(tempfile.mkdtemp()); tif = work / "lease.tif"; make_tiff(tif)
    rag = RAGAnything(
        config=RAGAnythingConfig(working_dir=str(work / "rag"), parser="mineru", parser_output_dir=str(work / "out")),
        llm_model_func=llm, vision_model_func=llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=embed),
    )
    extra = {"backend": "pipeline", "device": "cpu"}
    await rag.process_document_complete(str(tif), doc_id="lease", **extra)
    status = await rag.lightrag.doc_status.get_by_id("lease")
    content, _ = await rag.parse_document(str(tif), **extra)
    chunks = await rag.lightrag.text_chunks.get_by_ids(status["chunks_list"])
    stored = "\n".join(c["content"] for c in chunks)
    print("RESULT pages in TIFF: 3")
    print("RESULT status:", getattr(status["status"], "value", status["status"]))
    print("RESULT parsed blocks:", [(b.get("page_idx"), b.get("text")) for b in content])
    for text in TEXT:
        print("RESULT stored" if text.split()[0] in stored else "RESULT MISSING", "|", text)
    await rag.finalize_storages()

asyncio.run(main())

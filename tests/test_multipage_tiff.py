"""Every page of a scanned TIFF must be parsed, not only its first frame."""

import struct

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from raganything.parser import MineruParser, PaddleOCRParser  # noqa: E402

NEW_SUBFILE_TYPE = 254
SUBFILE_TYPE = 255


def _page(shade, size=(200, 100), mode="L"):
    return Image.new("L", size, shade).convert(mode)


def _save_tiff(path, frames, tags=None):
    """Write frames as one TIFF; tags maps a frame index to its extra tags."""
    infos = [(tags or {}).get(index, {}) for index in range(len(frames))]
    for frame, info in zip(frames[1:], infos[1:]):
        frame.encoderinfo = {"tiffinfo": info}
    frames[0].save(path, save_all=True, append_images=frames[1:], tiffinfo=infos[0])
    return path


@pytest.fixture
def mineru_pages(monkeypatch):
    """Record the mean shade of each page MinerU is given, per command."""
    commands = []

    def fake_run(cls, input_path, **kwargs):
        if str(input_path).endswith(".pdf"):
            pdfium = pytest.importorskip("pypdfium2")
            with pdfium.PdfDocument(str(input_path)) as pdf:
                images = [page.render().to_pil().convert("L") for page in pdf]
        else:
            with Image.open(input_path) as img:
                images = [img.convert("L")]
        commands.append([img.getpixel((5, 5)) for img in images])

    monkeypatch.setattr(MineruParser, "_run_mineru_command", classmethod(fake_run))
    return commands


def _assert_shades(actual, expected):
    assert len(actual) == len(expected)
    assert all(abs(a - b) <= 2 for a, b in zip(actual, expected)), actual


@pytest.mark.parametrize("suffix", [".tif", ".tiff"])
@pytest.mark.parametrize("mode", ["1", "L", "P", "RGB", "RGBA", "CMYK"])
def test_mineru_gets_every_page_in_one_command(tmp_path, mineru_pages, mode, suffix):
    # Bilevel scans only have black and white pages.
    shades = [0, 255, 0] if mode == "1" else [40, 120, 200]
    path = _save_tiff(tmp_path / f"scan{suffix}", [_page(s, mode=mode) for s in shades])

    MineruParser().parse_image(path, output_dir=tmp_path / "out")

    assert len(mineru_pages) == 1
    _assert_shades(mineru_pages[0], shades)


def test_mineru_single_page_tiff_is_still_converted_to_png(tmp_path, monkeypatch):
    path = _save_tiff(tmp_path / "scan.tif", [_page(40)])
    inputs = []
    monkeypatch.setattr(
        MineruParser,
        "_run_mineru_command",
        classmethod(lambda cls, input_path, **kwargs: inputs.append(input_path)),
    )

    MineruParser().parse_image(path, output_dir=tmp_path / "out")

    assert [path.suffix for path in inputs] == [".png"]


@pytest.mark.parametrize(
    "tags",
    [
        {NEW_SUBFILE_TYPE: 1},  # reduced-resolution copy
        {NEW_SUBFILE_TYPE: 3},  # reduced-resolution copy of one page
        {NEW_SUBFILE_TYPE: 4},  # transparency mask
        {SUBFILE_TYPE: 2},  # reduced-resolution copy, older tag
    ],
)
def test_previews_and_masks_are_not_pages(tmp_path, mineru_pages, tags):
    path = _save_tiff(
        tmp_path / "scan.tif",
        [_page(40), _page(90, (50, 25)), _page(200)],
        tags={0: {NEW_SUBFILE_TYPE: 2}, 1: tags, 2: {NEW_SUBFILE_TYPE: 2}},
    )

    MineruParser().parse_image(path, output_dir=tmp_path / "out")

    _assert_shades(mineru_pages[0], [40, 200])


def test_animated_gif_is_not_a_paged_document(tmp_path, mineru_pages):
    path = tmp_path / "animation.gif"
    _page(40).save(path, save_all=True, append_images=[_page(200)])

    MineruParser().parse_image(path, output_dir=tmp_path / "out")

    _assert_shades(mineru_pages[0], [40])


def test_tiff_with_damaged_next_frame_offset_keeps_its_page(tmp_path, mineru_pages):
    path = tmp_path / "scan.tif"
    _page(40).save(path)
    data = bytearray(path.read_bytes())
    directory = struct.unpack_from("<I", data, 4)[0]
    entries = struct.unpack_from("<H", data, directory)[0]
    struct.pack_into("<I", data, directory + 2 + 12 * entries, 10**6)
    path.write_bytes(data)

    MineruParser().parse_image(path, output_dir=tmp_path / "out")

    _assert_shades(mineru_pages[0], [40])


def test_damaged_later_page_is_reported(tmp_path, mineru_pages):
    path = _save_tiff(tmp_path / "scan.tif", [_page(s) for s in (40, 120, 200)])
    with Image.open(path) as img:
        img.seek(1)
        strip_offset = img.tag_v2[273][0]
    data = path.read_bytes()
    # Point the second page's pixels past the end of the file.
    broken = data.replace(
        struct.pack("<HHII", 273, 4, 1, strip_offset),
        struct.pack("<HHII", 273, 4, 1, len(data) + 10**6),
    )
    assert broken != data
    path.write_bytes(broken)

    with pytest.raises(RuntimeError, match="page 2 cannot be read"):
        MineruParser().parse_image(path, output_dir=tmp_path / "out")
    assert mineru_pages == []


def test_long_scan_keeps_page_order(tmp_path, mineru_pages):
    shades = [10 * n for n in range(1, 20)]
    path = _save_tiff(tmp_path / "scan.tif", [_page(s) for s in shades])

    MineruParser().parse_image(path, output_dir=tmp_path / "out")

    _assert_shades(mineru_pages[0], shades)


def test_paddleocr_gets_a_tiff_pillow_cannot_open(tmp_path, monkeypatch):
    class FakeOCR:
        def ocr(self, input_data, cls=True):
            return [f"read {input_data[-8:]}"]

    parser = PaddleOCRParser()
    monkeypatch.setattr(parser, "_get_ocr", lambda lang=None: FakeOCR())
    path = tmp_path / "scan.tif"
    path.write_bytes(b"II*\x00not readable by Pillow")

    assert [item["text"] for item in parser.parse_image(path)] == ["read scan.tif"]


def test_paddleocr_reads_every_page_with_its_page_index(tmp_path, monkeypatch):
    class FakeOCR:
        def ocr(self, input_data, cls=True):
            with Image.open(input_data) as img:
                return [f"shade {img.convert('L').getpixel((5, 5))}"]

    parser = PaddleOCRParser()
    monkeypatch.setattr(parser, "_get_ocr", lambda lang=None: FakeOCR())
    path = _save_tiff(tmp_path / "scan.tif", [_page(s) for s in (40, 120, 200)])

    assert parser.parse_image(path, page_idx=2) == [
        {"type": "text", "text": "shade 40", "page_idx": 2},
        {"type": "text", "text": "shade 120", "page_idx": 3},
        {"type": "text", "text": "shade 200", "page_idx": 4},
    ]

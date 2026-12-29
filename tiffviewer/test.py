"""Compares the browser decoder with Pillow, tifffile and imagecodecs.

    pip install pillow tifffile imagecodecs numpy
    python tiffviewer/test.py            (also needs Node.js)

Every fixture is generated on the fly, decoded by src/decoder.js in Node, and compared sample by sample.
"""

import json
import struct
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageCms

HERE = Path(__file__).parent
RUNNER = """
const fs = require("fs"), vm = require("vm"), [, , here, dir] = process.argv;
const ctx = vm.createContext({ TextDecoder, console });
ctx.self = ctx; ctx.window = ctx;
for (const f of ["vendor/pako_inflate.min.js", "vendor/UTIF.js", "vendor/fzstd.js", "src/decoder.js"])
  vm.runInContext(fs.readFileSync(here + "/" + f, "utf8"), ctx, { filename: f });
(async () => {
  for (const { name, page } of JSON.parse(fs.readFileSync(dir + "/cases.json"))) {
    let r;
    try {
      const b = fs.readFileSync(`${dir}/${name}.tif`);
      ctx.input = b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
      const img = await vm.runInContext(`(async (p) => { const f = openTiff(input); describe(f, f.pages[p]);
        const i = await decodePage(f, f.pages[p]); measure(i, 0);
        const t = renderTile(i, { L: 1, tx: 0, ty: 0, lo: 0, hi: i.full, band: 0 });
        return Object.assign(i, { kind: i.data.constructor.name, pages: f.pages.length, tile: [t.w, t.h] }); })`, ctx)(page);
      fs.writeFileSync(`${dir}/${name}.raw`, Buffer.from(img.data.buffer, img.data.byteOffset, img.data.byteLength));
      delete img.data;
      r = img;
    } catch (e) { r = { error: e.message }; }
    console.log(JSON.stringify({ name, ...r }));
  }
})();
"""

W, H = 203, 131  # odd sizes, so that padding mistakes show
yy, xx = np.mgrid[0:H, 0:W]
RGB = np.stack([xx * 255 // W, yy * 255 // H, (xx + yy) % 256], -1).astype("u1")
SMOOTH = np.stack([xx * 200 // W + 20, yy * 200 // H + 20, 128 + 60 * np.sin(xx / 30)], -1).astype("u1")
GREY = RGB[..., 2]
BITS = ((xx // 7 + yy // 5) % 2 == 0) | ((xx - 100) ** 2 + (yy - 60) ** 2 < 900) & (xx % 3 > 0)
BITS[40:44] = True
BITS[50:54] = False
cases = []  # name, page, expected array, tolerance


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        rng = np.random.default_rng(1)

        def add(name, expected, tol=0, page=0):
            cases.append((name, page, np.asarray(expected), tol))

        def tf(name, arr, expected=None, tol=0, **kw):
            tifffile.imwrite(d / f"{name}.tif", arr, **kw)
            add(name, arr if expected is None else expected, tol)

        def pil(name, im, expected, tol=0, **kw):
            im.save(d / f"{name}.tif", **kw)
            add(name, expected, tol)

        # compression, predictor, byte order, strips and tiles
        for comp in ["none", "lzw", "deflate", "packbits", "zstd"]:
            for order in "<>":
                e = "le" if order == "<" else "be"
                for pred in [False, True] if comp in ("lzw", "deflate", "zstd") else [False]:
                    for dtype in ["u1", "u2", "u4", "f4"]:
                        a = (RGB.astype("f8") * {"u1": 1, "u2": 257, "u4": 16843009, "f4": 1 / 255}[dtype]).astype(dtype)
                        tf(f"{comp}_{e}_{dtype}_{'pred' if pred else 'plain'}", a, photometric="rgb", byteorder=order,
                           compression=None if comp == "none" else comp, predictor=pred, rowsperstrip=17)
        tf("noise_lzw", rng.integers(0, 256, (H, W, 3), "u1"), photometric="rgb", compression="lzw")
        tf("flat_lzw", np.zeros((900, 900), "u1"), compression="lzw", rowsperstrip=900)
        tf("tiled", RGB, photometric="rgb", tile=(32, 48), compression="deflate")
        tf("tiled_f4_pred", (GREY / 7).astype("f4"), tile=(32, 48), compression="lzw", predictor=True, byteorder=">")
        tf("planar", np.moveaxis(RGB, -1, 0), RGB, photometric="rgb", planarconfig="separate", compression="lzw", rowsperstrip=20)
        tf("planar_tiled", np.moveaxis(RGB, -1, 0), RGB, photometric="rgb", planarconfig="separate", tile=(32, 48))
        tf("bigtiff", RGB, photometric="rgb", bigtiff=True, compression="deflate")
        tf("bigtiff_be", RGB, photometric="rgb", bigtiff=True, byteorder=">")
        for t in ["i1", "i2", "i4", "f2", "f8", "u8", "i8"]:
            a = (GREY.astype("f8") - 100).clip(0 if t == "u8" else None).astype(t)
            want = a.astype("f4") if t == "f2" else a.astype("f8") if t[1] == "8" else a
            for order in "<>":
                tf(f"grey_{t}_{'le' if order == '<' else 'be'}", a, want, byteorder=order, photometric="minisblack")
        for bits in [2, 4, 6, 10, 12, 14]:
            a = (RGB.astype("u2") * (2**bits - 1) // 255).astype("u1" if bits < 8 else "u2")
            tf(f"packed_{bits}", a, bitspersample=bits, photometric="rgb")
        rgba = np.dstack([RGB, GREY])
        tf("rgba", rgba, photometric="rgb", extrasamples=["unassalpha"])
        tf("multiband", np.dstack([RGB, GREY, GREY]), photometric="minisblack", planarconfig="contig", extrasamples=["unspecified"] * 4)
        tifffile.imwrite(d / "pages.tif", np.stack([GREY, 255 - GREY, GREY // 2]), photometric="minisblack")
        for i, a in enumerate([GREY, 255 - GREY, GREY // 2]):
            if i:
                (d / f"pages{i}.tif").write_bytes((d / "pages.tif").read_bytes())
            add("pages" + (str(i) if i else ""), a, page=i)

        # bilevel and fax: samples are raw, so 1 means black when white is zero
        one = Image.fromarray(BITS)
        for comp, name in [("group3", "g3"), ("group4", "g4"), ("tiff_ccitt", "rle"), ("tiff_lzw", "lzw"), (None, "raw")]:
            pil(f"bits_{name}", one, BITS, compression=comp)
        pil("g3_2d", one, BITS, compression="group3", tiffinfo={292: 1})
        pil("g3_fill", one, BITS, compression="group3", tiffinfo={292: 5})
        pil("g4_strips", one, BITS, compression="group4", tiffinfo={278: 16})
        pil("g4_flip", one, BITS, compression="group4", tiffinfo={266: 2})
        noise = rng.random((300, 3001)) < 0.5
        pil("g4_noise", Image.fromarray(noise), noise, compression="group4")
        wide = np.zeros((20, 9000), bool)
        wide[5:9, 3000:8800] = True
        for c in ["group3", "group4"]:
            pil(f"wide_{c}", Image.fromarray(wide), wide, compression=c)

        # colour models; JPEG is lossy, so compare with libtiff within a tolerance
        smooth = Image.fromarray(SMOOTH)
        for name, kw in [("jpeg", {}), ("jpeg_strips", {"tiffinfo": {278: 16}})]:
            smooth.save(d / f"{name}.tif", compression="jpeg", quality=95, **kw)
            add(name, np.array(Image.open(d / f"{name}.tif").convert("RGB")), 6)
        tifffile.imwrite(d / "jpeg_tiles.tif", SMOOTH, photometric="rgb", compression="jpeg", tile=(64, 64))
        add("jpeg_tiles", tifffile.imread(d / "jpeg_tiles.tif"), 20)  # chroma is upsampled differently
        smooth.convert("L").save(d / "jpeg_grey.tif", compression="jpeg", quality=95)
        add("jpeg_grey", np.array(Image.open(d / "jpeg_grey.tif")), 3)
        pal = smooth.quantize(40)
        pil("palette", pal, np.array(pal.convert("RGB")), compression="tiff_lzw")
        srgb, cielab = ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB")
        lab = ImageCms.profileToProfile(smooth, srgb, cielab, outputMode="LAB")
        pil("lab", lab, np.array(ImageCms.profileToProfile(lab, cielab, srgb, outputMode="RGB")), 24)  # 8 bit a and b
        white = np.zeros((H, W, 4), "u1")
        tf("cmyk_white", white, np.full((H, W, 3), 255, "u1"), 1, photometric="separated")
        tf("cmyk16_white", white.astype("u2"), np.full((H, W, 3), 255, "u1"), 1, photometric="separated")
        ycc = np.array(smooth.convert("YCbCr"))
        tf("ycc_444", ycc, SMOOTH, 3, photometric="ycbcr")

        # hand written: old style JPEG and subsampled raw YCbCr
        buf = BytesIO()
        smooth.save(buf, "JPEG", quality=95, subsampling=0)
        jpg = buf.getvalue()
        write_raw(d / "old_jpeg.tif", jpg, {258: (3, [8] * 3), 259: (3, [6]), 262: (3, [6]), 277: (3, [3]), 513: (4, ["data"]), 514: (4, [len(jpg)])})
        add("old_jpeg", np.array(Image.open(BytesIO(jpg))), 6)
        pad = np.pad(ycc, ((0, H % 2), (0, W % 2), (0, 0)), "edge").astype("f4")
        c = pad[..., 1:].reshape(pad.shape[0] // 2, 2, pad.shape[1] // 2, 2, 2).mean((1, 3)).round().astype("u1")
        y = pad[..., 0].astype("u1")
        units = np.dstack([y[0::2, 0::2], y[0::2, 1::2], y[1::2, 0::2], y[1::2, 1::2], c])
        write_raw(d / "ycc_420.tif", units.tobytes(), {258: (3, [8] * 3), 259: (3, [1]), 262: (3, [6]), 277: (3, [3]), 530: (3, [2, 2])})
        add("ycc_420", SMOOTH, 8)

        # damaged input must not hang, and must keep the readable part
        whole = (d / "deflate_le_u1_plain.tif").read_bytes()
        info = tifffile.TiffFile(d / "deflate_le_u1_plain.tif").pages[0]
        cut = bytearray(whole)
        cut[info.dataoffsets[3] : info.dataoffsets[3] + info.databytecounts[3]] = b"\xff" * info.databytecounts[3]
        (d / "damaged.tif").write_bytes(cut)
        broken = RGB.copy()
        broken[51:68] = 0
        add("damaged", broken)
        (d / "not_a_tiff.tif").write_bytes(jpg)
        add("not_a_tiff", [])

        (d / "cases.json").write_text(json.dumps([{"name": n, "page": p} for n, p, *_ in cases]))
        run = subprocess.run(["node", "-e", RUNNER, "x", str(HERE), str(d)], capture_output=True, text=True, timeout=300)
        print(run.stderr, end="")
        failed = check(d, [json.loads(line) for line in run.stdout.splitlines()])
    print(f"{len(cases) - failed} of {len(cases)} passed")
    raise SystemExit(bool(failed))


def write_raw(path, data, tags):
    tags = {256: (4, [W]), 257: (4, [H]), 273: (4, ["data"]), 278: (4, [H]), 279: (4, [len(data)]), **tags}
    base = 8 + 2 + 12 * len(tags) + 4
    out, extra = struct.pack("<2sHIH", b"II", 42, 8, len(tags)), b""
    start = base + 64
    for tag, (kind, vals) in sorted(tags.items()):
        raw = b"".join(struct.pack("<H" if kind == 3 else "<I", start if v == "data" else v) for v in vals)
        if len(raw) > 4:
            field, extra = struct.pack("<I", base + len(extra)), extra + raw
        else:
            field = raw.ljust(4, b"\0")
        out += struct.pack("<HHI", tag, kind, len(vals)) + field
    path.write_bytes(out + b"\0" * 4 + extra.ljust(64, b"\0") + data)


def check(d, results):
    failed = len(cases) - len(results)
    for (name, _, want, tol), r in zip(cases, results):
        problem = ""
        if name == "not_a_tiff":
            problem = "" if "geen TIFF" in r.get("error", "") else "should be refused"
        elif "error" in r:
            problem = r["error"]
        elif name == "damaged" and not r["damaged"]:
            problem = "damage not reported"
        elif name != "damaged" and r["damaged"]:
            problem = f"{r['damaged']} blocks reported as damaged"
        else:
            kind = r["kind"].replace("Clamped", "").replace("Array", "").lower()
            got = np.fromfile(d / f"{name}.raw", kind).reshape(r["h"], r["w"], r["spp"])
            want = want.reshape(want.shape[0], want.shape[1], -1).astype("f8")
            if want.max() == 1 and r["invert"]:
                want = 1 - want
            if got.shape != want.shape:
                problem = f"shape {got.shape}, expected {want.shape}"
            else:
                diff = np.abs(got.astype("f8") - want)
                if diff.max() > tol or diff.mean() > min(tol, 2):
                    problem = f"difference up to {diff.max()} (mean {diff.mean():.2f}), allowed {tol}"
        if problem:
            failed += 1
            print(f"FAIL {name}: {problem}")
    return failed


if __name__ == "__main__":
    main()

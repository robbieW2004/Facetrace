/* TIFF decoder. Runs inside a Web Worker, together with the libraries in ../vendor:
 *   pako  (Deflate), fzstd (Zstandard), UTIF.JpegDecoder (JPEG).
 * Everything else (container, LZW, PackBits, CCITT fax, predictors, colour) is done here.
 */
"use strict";

const TILE = 1024;

const TAGS = {
  254: "NewSubfileType", 255: "SubfileType", 256: "ImageWidth", 257: "ImageLength", 258: "BitsPerSample",
  259: "Compression", 262: "PhotometricInterpretation", 263: "Threshholding", 266: "FillOrder", 269: "DocumentName",
  270: "ImageDescription", 271: "Make", 272: "Model", 273: "StripOffsets", 274: "Orientation", 277: "SamplesPerPixel",
  278: "RowsPerStrip", 279: "StripByteCounts", 280: "MinSampleValue", 281: "MaxSampleValue", 282: "XResolution",
  283: "YResolution", 284: "PlanarConfiguration", 285: "PageName", 292: "T4Options", 293: "T6Options",
  296: "ResolutionUnit", 297: "PageNumber", 301: "TransferFunction", 305: "Software", 306: "DateTime", 315: "Artist",
  316: "HostComputer", 317: "Predictor", 318: "WhitePoint", 319: "PrimaryChromaticities", 320: "ColorMap",
  321: "HalftoneHints", 322: "TileWidth", 323: "TileLength", 324: "TileOffsets", 325: "TileByteCounts", 330: "SubIFDs",
  332: "InkSet", 333: "InkNames", 334: "NumberOfInks", 336: "DotRange", 337: "TargetPrinter", 338: "ExtraSamples",
  339: "SampleFormat", 340: "SMinSampleValue", 341: "SMaxSampleValue", 347: "JPEGTables", 512: "JPEGProc",
  513: "JPEGInterchangeFormat", 514: "JPEGInterchangeFormatLength", 529: "YCbCrCoefficients", 530: "YCbCrSubSampling",
  531: "YCbCrPositioning", 532: "ReferenceBlackWhite", 700: "XMP", 33432: "Copyright", 33434: "ExposureTime",
  33437: "FNumber", 33550: "ModelPixelScale", 33723: "IPTC", 33922: "ModelTiepoint", 34377: "Photoshop", 34665: "ExifIFD",
  34675: "ICCProfile", 34735: "GeoKeyDirectory", 34736: "GeoDoubleParams", 34737: "GeoAsciiParams", 34853: "GPSInfoIFD",
  34855: "ISOSpeedRatings", 36867: "DateTimeOriginal", 36868: "DateTimeDigitized", 37386: "FocalLength",
  42036: "LensModel", 42112: "GDALMetadata", 42113: "GDALNoData", 50706: "DNGVersion",
};

const COMPRESSION = {
  1: "Geen", 2: "CCITT RLE", 3: "CCITT Groep 3", 4: "CCITT Groep 4", 5: "LZW", 6: "JPEG (oude stijl)", 7: "JPEG",
  8: "Deflate", 32773: "PackBits", 32809: "ThunderScan", 32946: "Deflate", 33003: "JPEG 2000", 33005: "JPEG 2000",
  34676: "SGI LogLuv", 34677: "SGI LogLuv 24", 34712: "JPEG 2000", 34887: "LERC", 34892: "JPEG (lossy DNG)",
  34925: "LZMA", 50000: "Zstandard", 50001: "WebP", 50002: "JPEG XL",
};
const DECODABLE = new Set([1, 2, 3, 4, 5, 6, 7, 8, 32773, 32946, 34892, 50000, 50001]);

const PHOTOMETRIC = {
  0: "Grijs (wit is nul)", 1: "Grijs", 2: "RGB", 3: "Palet", 4: "Masker", 5: "CMYK", 6: "YCbCr", 8: "CIE Lab",
  9: "ICC Lab", 10: "ITU Lab", 32803: "Kleurfilter (ruwe sensor)", 32844: "LogL", 32845: "LogLuv", 34892: "Lineair RGB",
};

/* ---------- container ---------- */

const TYPE_SIZE = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4, 0, 0, 8, 8, 8];

function openTiff(buffer) {
  const v = new DataView(buffer);
  const order = buffer.byteLength >= 8 ? v.getUint16(0) : 0;
  const le = order === 0x4949;
  const magic = le || order === 0x4d4d ? v.getUint16(2, le) : 0;
  if (magic !== 42 && magic !== 43) throw new Error("Dit is geen TIFF bestand.");
  const big = magic === 43;
  const u64 = (o) => Number(v.getBigUint64(o, le));
  const file = { buffer, v, le, big, u64, pages: [] };
  const seen = new Set();
  let at = big ? u64(8) : v.getUint32(4, le);
  while (at && !seen.has(at) && at < buffer.byteLength) {
    seen.add(at);
    let ifd;
    try { ifd = readIfd(file, at); } catch (e) { break; } // truncated directory: keep the pages found so far
    if (ifd.has(256) && ifd.has(257)) file.pages.push(ifd);
    at = ifd.next;
  }
  if (!file.pages.length) throw new Error("Dit TIFF bestand bevat geen leesbare pagina.");
  return file;
}

class Ifd {
  constructor(file) { this.file = file; this.entries = new Map(); this.next = 0; }
  has(tag) { return this.entries.has(tag); }
  /** All values of a tag as an array, or null. Rationals become numbers. */
  all(tag, limit = Infinity) {
    const e = this.entries.get(tag);
    if (!e) return null;
    const { v, le, u64 } = this.file;
    const size = TYPE_SIZE[e.type];
    const room = Math.max(0, Math.floor((v.byteLength - e.at) / size));
    const n = Math.min(e.count, limit, room), out = new Array(n);
    for (let i = 0, o = e.at; i < n; i++, o += size) {
      switch (e.type) {
        case 1: case 2: case 7: out[i] = v.getUint8(o); break;
        case 3: out[i] = v.getUint16(o, le); break;
        case 4: case 13: out[i] = v.getUint32(o, le); break;
        case 5: out[i] = v.getUint32(o, le) / v.getUint32(o + 4, le); break;
        case 6: out[i] = v.getInt8(o); break;
        case 8: out[i] = v.getInt16(o, le); break;
        case 9: out[i] = v.getInt32(o, le); break;
        case 10: out[i] = v.getInt32(o, le) / v.getInt32(o + 4, le); break;
        case 11: out[i] = v.getFloat32(o, le); break;
        case 12: out[i] = v.getFloat64(o, le); break;
        case 16: case 18: out[i] = u64(o); break;
        case 17: out[i] = Number(v.getBigInt64(o, le)); break;
      }
    }
    return out;
  }
  get(tag, fallback) {
    const a = this.all(tag, 1);
    return a && a.length ? a[0] : fallback;
  }
  bytes(tag) {
    const e = this.entries.get(tag);
    if (!e) return null;
    const end = Math.min(this.file.buffer.byteLength, e.at + e.count * TYPE_SIZE[e.type]);
    return new Uint8Array(this.file.buffer, e.at, Math.max(0, end - e.at));
  }
  text(tag) {
    const b = this.bytes(tag);
    if (!b) return "";
    let s;
    try { s = new TextDecoder("utf-8", { fatal: true }).decode(b); }
    catch (e) { s = new TextDecoder("latin1").decode(b); }
    return s.replace(/\0+$/, "").replace(/\0/g, "\n").trim();
  }
}

function readIfd(file, at) {
  const { v, le, big, u64 } = file, ifd = new Ifd(file);
  const count = big ? u64(at) : v.getUint16(at, le);
  const step = big ? 20 : 12, inline = big ? 8 : 4;
  let o = at + (big ? 8 : 2);
  for (let i = 0; i < count; i++, o += step) {
    const tag = v.getUint16(o, le), type = v.getUint16(o + 2, le);
    const n = big ? u64(o + 4) : v.getUint32(o + 4, le);
    const size = TYPE_SIZE[type];
    if (!size) continue;
    const field = o + (big ? 12 : 8);
    const where = n * size <= inline ? field : big ? u64(field) : v.getUint32(field, le);
    if (where < file.buffer.byteLength) ifd.entries.set(tag, { type, count: n, at: where });
  }
  ifd.next = o + inline <= file.buffer.byteLength ? (big ? u64(o) : v.getUint32(o, le)) : 0;
  return ifd;
}

/* ---------- codecs ---------- */

function unpackBits(src, size) {
  const out = new Uint8Array(size);
  let i = 0, o = 0;
  while (i < src.length && o < size) {
    const n = src[i++];
    if (n < 128) { for (let k = 0; k <= n && o < size && i < src.length; k++) out[o++] = src[i++]; }
    else if (n > 128) { const e = Math.min(size, o + 257 - n); out.fill(src[i++], o, e); o = e; }
  }
  return out;
}

function unLzw(src, size) {
  if (src[0] === 0 && src[1] & 1) throw new Error("Een verouderde LZW variant (van voor 1992) wordt niet ondersteund.");
  const out = new Uint8Array(size);
  const prefix = new Uint16Array(4097), suffix = new Uint8Array(4097), length = new Uint16Array(4097);
  for (let i = 0; i < 256; i++) { suffix[i] = i; length[i] = 1; }
  let next = 258, width = 9, prev = -1, acc = 0, bits = 0, i = 0, o = 0;
  while (o < size) {
    while (bits < width && i < src.length) { acc = ((acc << 8) | src[i++]) & 0xffffff; bits += 8; }
    if (bits < width) break;
    const code = (acc >>> (bits - width)) & ((1 << width) - 1);
    bits -= width;
    if (code === 257) break;
    if (code === 256) { next = 258; width = 9; prev = -1; continue; }
    if (prev < 0) { if (code > 255) throw new Error("De LZW gegevens zijn beschadigd."); out[o++] = code; prev = code; continue; }
    if (code > next) throw new Error("De LZW gegevens zijn beschadigd.");
    if (next < 4096) {
      let c = code < next ? code : prev;
      while (length[c] > 1) c = prefix[c]; // first byte of the string
      prefix[next] = prev; suffix[next] = suffix[c]; length[next] = length[prev] + 1;
      next++;
    }
    const n = length[code];
    let c = code;
    for (let p = o + n - 1; p >= o; p--) { if (p < size) out[p] = suffix[c]; c = prefix[c]; }
    o += n;
    prev = code;
    if (next >= (1 << width) - 1 && width < 12) width++;
  }
  return out;
}

function inflate(src, size) {
  const z = new pako.Inflate({ chunkSize: Math.max(1024, Math.min(size, 1 << 26)) });
  const parts = [];
  z.onData = (c) => parts.push(c);
  z.push(src, true);
  if (z.err) { // damaged or truncated stream: recover whatever was written before the error
    const { output, next_out } = z.strm, last = parts[parts.length - 1];
    if (next_out && !(last && last.buffer === output.buffer)) parts.push(output.subarray(0, next_out));
    if (!parts.length) throw new Error("De Deflate gegevens zijn beschadigd.");
  }
  if (parts.length === 1) return parts[0];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

/* CCITT T.4 / T.6. Code tables as bit strings, expanded to a 13 bit prefix lookup: run << 4 | code length. */
const FAX = (() => {
  const W = "00110101 000111 0111 1000 1011 1100 1110 1111 10011 10100 00111 01000 001000 000011 110100 110101 101010 101011 0100111 0001100 0001000 0010111 0000011 0000100 0101000 0101011 0010011 0100100 0011000 00000010 00000011 00011010 00011011 00010010 00010011 00010100 00010101 00010110 00010111 00101000 00101001 00101010 00101011 00101100 00101101 00000100 00000101 00001010 00001011 01010010 01010011 01010100 01010101 00100100 00100101 01011000 01011001 01011010 01011011 01001010 01001011 00110010 00110011 00110100";
  const WM = "11011 10010 010111 0110111 00110110 00110111 01100100 01100101 01101000 01100111 011001100 011001101 011010010 011010011 011010100 011010101 011010110 011010111 011011000 011011001 011011010 011011011 010011000 010011001 010011010 011000 010011011";
  const B = "0000110111 010 11 10 011 0011 0010 00011 000101 000100 0000100 0000101 0000111 00000100 00000111 000011000 0000010111 0000011000 0000001000 00001100111 00001101000 00001101100 00000110111 00000101000 00000010111 00000011000 000011001010 000011001011 000011001100 000011001101 000001101000 000001101001 000001101010 000001101011 000011010010 000011010011 000011010100 000011010101 000011010110 000011010111 000001101100 000001101101 000011011010 000011011011 000001010100 000001010101 000001010110 000001010111 000001100100 000001100101 000001010010 000001010011 000000100100 000000110111 000000111000 000000100111 000000101000 000001011000 000001011001 000000101011 000000101100 000001011010 000001100110 000001100111";
  const BM = "0000001111 000011001000 000011001001 000001011011 000000110011 000000110100 000000110101 0000001101100 0000001101101 0000001001010 0000001001011 0000001001100 0000001001101 0000001110010 0000001110011 0000001110100 0000001110101 0000001110110 0000001110111 0000001010010 0000001010011 0000001010100 0000001010101 0000001011010 0000001011011 0000001100100 0000001100101";
  const X = "00000001000 00000001100 00000001101 000000010010 000000010011 000000010100 000000010101 000000010110 000000010111 000000011100 000000011101 000000011110 000000011111";
  const build = (width, groups) => {
    const t = new Int32Array(1 << width).fill(-1);
    for (const [codes, start, step] of groups) codes.split(" ").forEach((c, i) => {
      const lo = parseInt(c, 2) << (width - c.length);
      t.fill(((start + i * step) << 4) | c.length, lo, lo + (1 << (width - c.length)));
    });
    return t;
  };
  return {
    white: build(13, [[W, 0, 1], [WM, 64, 64], [X, 1792, 64]]),
    black: build(13, [[B, 0, 1], [BM, 64, 64], [X, 1792, 64]]),
    // 2D modes: 0..6 = vertical offset + 3, 7 = pass, 8 = horizontal
    mode: build(7, [["0000010 000010 010 1 011 000011 0000011 0001 001", 0, 1]]),
  };
})();

/** Returns one byte per pixel, 1 = black. kind: 2 = RLE, 3 = Group 3, 4 = Group 4. */
function unFax(src, w, h, kind, options) {
  const out = new Uint8Array(w * h), total = src.length * 8;
  let pos = 0, damaged = false;
  const peek = (n) => {
    const i = pos >> 3;
    const word = ((src[i] || 0) << 16) | ((src[i + 1] || 0) << 8) | (src[i + 2] || 0);
    return (word >> (24 - (pos & 7) - n)) & ((1 << n) - 1);
  };
  const run = (black) => {
    const table = black ? FAX.black : FAX.white;
    for (let sum = 0; ;) {
      const e = table[peek(13)];
      if (e < 0) return -1;
      pos += e & 15;
      sum += e >> 4;
      if (e >> 4 < 64) return sum;
    }
  };
  const skipEol = () => { // consumes fill bits and one end of line code, if present
    const start = pos;
    while (pos < total && !peek(1)) pos++;
    if (pos < total && pos - start >= 11) { pos++; return true; }
    pos = start;
    return false;
  };
  const twoD = kind === 4 || (kind === 3 && options & 1);
  let ref = [];
  for (let y = 0; y < h && pos < total; y++) {
    let flat = kind !== 4;
    if (kind === 2) pos = (pos + 7) & ~7;
    if (kind === 3) {
      let eols = 0;
      while (skipEol()) { eols++; if (twoD) flat = peek(1) === 1, pos++; if (eols === 6) break; }
      if (eols > 1 && y > 0) break; // return to control: end of the page
    }
    const cur = []; // changing elements; even index = white to black
    const turn = (x) => { x = Math.min(x, w); if (cur.length && cur[cur.length - 1] === x) cur.pop(); else cur.push(x); };
    let a0 = -1, black = 0, lb = 0, ok = true;
    while (a0 < w) {
      if (flat) {
        const n = run(black);
        if (n < 0) { ok = false; break; }
        a0 = Math.max(a0, 0) + n;
        if (a0 < w) turn(a0);
        black ^= 1;
        continue;
      }
      const e = FAX.mode[peek(7)];
      if (e < 0) { ok = false; break; }
      pos += e & 15;
      const mode = e >> 4;
      while (lb < ref.length && ref[lb] <= a0) lb++;
      const b = (lb & 1) === black ? lb : lb + 1;
      const b1 = b < ref.length ? ref[b] : w;
      if (mode < 7) { a0 = b1 + mode - 3; if (a0 < w) turn(Math.max(a0, 0)); black ^= 1; }
      else if (mode === 7) a0 = b + 1 < ref.length ? ref[b + 1] : w;
      else {
        const r1 = run(black), r2 = r1 < 0 ? -1 : run(black ^ 1);
        if (r2 < 0) { ok = false; break; }
        const a1 = Math.max(a0, 0) + r1;
        a0 = a1 + r2;
        turn(a1); turn(a0);
      }
    }
    if (!ok) {
      if (kind === 4 && peek(12) === 1) break; // end of block
      damaged = true;
      if (kind === 4) break;
      while (pos < total && peek(12) !== 1) pos++; // resynchronise on the next end of line
    }
    for (let i = 0; i < cur.length; i += 2) {
      const end = i + 1 < cur.length ? cur[i + 1] : ok ? w : cur[i];
      if (cur[i] < end) out.fill(1, y * w + cur[i], y * w + end);
    }
    ref = cur;
  }
  return { data: out, w, h, damaged };
}

function unJpeg(src, tables, ycc) {
  if (tables && tables.length > 4) { // splice the shared tables in front of the abbreviated stream
    let end = tables.length;
    if (tables[end - 2] === 0xff && tables[end - 1] === 0xd9) end -= 2;
    const skip = src[0] === 0xff && src[1] === 0xd8 ? 2 : 0;
    const joined = new Uint8Array(end + src.length - skip);
    joined.set(tables.subarray(0, end));
    joined.set(src.subarray(skip), end);
    src = joined;
  }
  for (let i = 2; i + 4 < src.length && src[i] === 0xff && src[i + 1] !== 0xda; i += 2 + ((src[i + 2] << 8) | src[i + 3])) {
    const m = src[i + 1];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc && (m > 0xc2 || src[i + 4] !== 8))
      throw new Error("Deze JPEG variant (verliesvrij of 12 bits) wordt niet ondersteund.");
  }
  const j = new UTIF.JpegDecoder({ w: ycc ? 1 : 0 });
  try { j.parse(src); } catch (e) { throw new Error("De JPEG gegevens zijn beschadigd."); }
  const data = j.getData({ width: j.width, height: j.height, forceRGB: false, isSourcePDF: true });
  return { data: new Uint8Array(data.buffer), w: j.width, h: j.height, spp: data.length / (j.width * j.height) };
}

async function unWebp(src) {
  const bmp = await createImageBitmap(new Blob([src], { type: "image/webp" }), { premultiplyAlpha: "none" });
  const ctx = new OffscreenCanvas(bmp.width, bmp.height).getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  return { data: new Uint8Array(ctx.getImageData(0, 0, bmp.width, bmp.height).data.buffer), w: bmp.width, h: bmp.height, spp: 4 };
}

/* ---------- bytes to samples ---------- */

function halfToFloat(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const x = u16[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
    out[i] = s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15));
  }
  return out;
}

/** Turns raw rows into a typed array of samples in native byte order, with the predictor undone. */
function toSamples(bytes, perRow, rows, spp, bps, format, predictor, le) {
  const rowBytes = Math.ceil((perRow * bps) / 8), need = rowBytes * rows;
  let b;
  if (bytes.length >= need) b = bytes.slice(0, need);
  else { b = new Uint8Array(need); b.set(bytes); }

  if (predictor === 3) { // floating point: bytes are split into planes, most significant first, then differenced
    const size = bps / 8, row = new Uint8Array(rowBytes);
    for (let y = 0; y < rows; y++) {
      const r = b.subarray(y * rowBytes, (y + 1) * rowBytes);
      for (let i = spp; i < rowBytes; i++) r[i] += r[i - spp];
      row.set(r);
      for (let i = 0; i < perRow; i++) for (let k = 0; k < size; k++) r[i * size + size - 1 - k] = row[k * perRow + i];
    }
    le = true;
  }

  let s;
  if (bps === 8) s = b;
  else if (bps === 16 || bps === 32 || bps === 64) {
    if (!le) {
      if (bps === 16) for (let i = 0; i < need; i += 2) { const t = b[i]; b[i] = b[i + 1]; b[i + 1] = t; }
      else for (let i = 0, n = bps / 8; i < need; i += n) for (let p = i, q = i + n - 1; p < q; p++, q--) { const t = b[p]; b[p] = b[q]; b[q] = t; }
    }
    s = bps === 16 ? new Uint16Array(b.buffer) : bps === 32 ? new Uint32Array(b.buffer) : new BigUint64Array(b.buffer);
  } else {
    if (bps > 32 || format === 3) throw new Error(`${bps} bits per kanaal wordt niet ondersteund.`);
    s = new (bps < 8 ? Uint8Array : bps < 16 ? Uint16Array : Uint32Array)(perRow * rows);
    for (let y = 0, o = 0; y < rows; y++) {
      let bit = y * rowBytes * 8;
      for (let i = 0; i < perRow; i++) {
        let val = 0;
        for (let left = bps; left > 0;) {
          const free = 8 - (bit & 7), take = Math.min(free, left);
          val = val * (1 << take) + ((b[bit >> 3] >> (free - take)) & ((1 << take) - 1));
          bit += take; left -= take;
        }
        if (format === 2 && val >= 2 ** (bps - 1)) val -= 2 ** bps;
        s[o++] = val;
      }
    }
    if (format === 2) s = new (bps < 8 ? Int8Array : bps < 16 ? Int16Array : Int32Array)(s.buffer);
  }
  if (predictor === 2) for (let y = 0; y < rows; y++)
    for (let i = y * perRow + spp, e = (y + 1) * perRow; i < e; i++) s[i] += s[i - spp];

  if (format === 3) return bps === 16 ? halfToFloat(s) : bps === 32 ? new Float32Array(s.buffer) : new Float64Array(s.buffer);
  if (bps === 64) return Float64Array.from(format === 2 ? new BigInt64Array(s.buffer) : s, Number);
  if (format === 2 && bps >= 8 && bps % 8 === 0) return bps === 8 ? new Int8Array(s.buffer) : bps === 16 ? new Int16Array(s.buffer) : new Int32Array(s.buffer);
  return s;
}

/** Uncompressed YCbCr stores blocks of h*v luma samples followed by one Cb and one Cr. */
function unpackYcc(b, w, rows, hs, vs) {
  const out = new Uint8Array(w * rows * 3);
  const bw = Math.ceil(w / hs), unit = hs * vs + 2;
  for (let by = 0, p = 0; by * vs < rows; by++) for (let bx = 0; bx < bw; bx++, p += unit)
    for (let y = 0; y < vs; y++) for (let x = 0; x < hs; x++) {
      const px = bx * hs + x, py = by * vs + y;
      if (px >= w || py >= rows) continue;
      const o = (py * w + px) * 3;
      out[o] = b[p + y * hs + x]; out[o + 1] = b[p + unit - 2]; out[o + 2] = b[p + unit - 1];
    }
  return out;
}

const REVERSED = Uint8Array.from({ length: 256 }, (_, i) => { let r = 0; for (let k = 0; k < 8; k++) r |= ((i >> k) & 1) << (7 - k); return r; });

/* ---------- decoding one page ---------- */

/** Resolves to { w, h, data, spp, rgb, alpha, premultiplied, bands, full, float, nodata, invert, damaged }. */
async function decodePage(file, ifd, progress = () => {}) {
  const w = ifd.get(256), h = ifd.get(257);
  const comp = ifd.get(259, 1), photo = ifd.get(262, ifd.get(277, 1) >= 3 ? 2 : 1);
  const spp = ifd.get(277, 1), planar = ifd.get(284, 1) === 2 && spp > 1;
  const depths = ifd.all(258) || [1], bps = depths[0];
  const format = ifd.get(339, 1);
  if (!w || !h) throw new Error("Deze pagina heeft geen geldige afmetingen.");
  if (!DECODABLE.has(comp)) throw new Error(`De compressie ${COMPRESSION[comp] || "met code " + comp} wordt niet ondersteund.`);
  if (photo === 32844 || photo === 32845) throw new Error(`Het kleurmodel ${PHOTOMETRIC[photo]} wordt niet ondersteund.`);
  if (depths.some((d) => d !== bps)) throw new Error("Kanalen met verschillende bitdieptes worden niet ondersteund.");
  if (format === 5 || format === 6) throw new Error("Complexe getallen worden niet ondersteund.");
  if (w * h * spp > 2 ** 31) throw new Error("Deze pagina is te groot voor het geheugen van de browser.");

  const jpeg = comp === 6 || comp === 7 || comp === 34892;
  const predictor = [5, 8, 32946, 50000].includes(comp) ? ifd.get(317, 1) : 1;
  const flip = ifd.get(266, 1) === 2 && !jpeg;
  const sub = ifd.all(530) || [2, 2];
  const packedYcc = photo === 6 && !jpeg && comp !== 50001 && !planar && spp === 3 && bps === 8 && (sub[0] > 1 || sub[1] > 1);
  const tables = ifd.bytes(347);

  const tiled = ifd.has(322);
  const cw = tiled ? ifd.get(322) : w;
  const ch = tiled ? ifd.get(323) : Math.min(h, ifd.get(278, h) || h);
  const nx = Math.ceil(w / cw), ny = Math.ceil(h / ch), planes = planar ? spp : 1, cspp = planar ? 1 : spp;
  let offsets = ifd.all(tiled && ifd.has(324) ? 324 : 273), counts = ifd.all(tiled && ifd.has(325) ? 325 : 279) || [];
  if (comp === 6) {
    // Old style JPEG: supported when the file holds one complete JPEG stream.
    const at = ifd.get(513, offsets ? offsets[0] : 0);
    const b = new Uint8Array(file.buffer);
    if (b[at] !== 0xff || b[at + 1] !== 0xd8) throw new Error("Deze variant van JPEG (oude stijl) wordt niet ondersteund.");
    const img = unJpeg(b.subarray(at), null, photo === 6);
    if (img.w < w || img.h < h) throw new Error("Deze variant van JPEG (oude stijl) wordt niet ondersteund.");
    const data = new Uint8Array(w * h * img.spp);
    for (let y = 0; y < h; y++) data.set(img.data.subarray(y * img.w * img.spp, (y * img.w + w) * img.spp), y * w * img.spp);
    return finish(ifd, { w, h, data, spp: img.spp, photo: img.spp === 1 ? 1 : photo === 6 ? 2 : photo, bps: 8, format: 1, damaged: 0 });
  }
  if (!offsets) throw new Error("Deze pagina bevat geen beeldgegevens.");

  let data = null, outSpp = spp, damaged = 0, first = null, done = 0;
  const total = Math.min(offsets.length, nx * ny * planes);
  const rawRow = packedYcc ? 0 : Math.ceil((cw * cspp * bps) / 8);
  for (let i = 0; i < total; i++) {
    const p = Math.floor(i / (nx * ny)), ty = Math.floor(i / nx) % ny, tx = i % nx;
    const rows = tiled ? ch : Math.min(ch, h - ty * ch);
    const size = packedYcc ? Math.ceil(cw / sub[0]) * Math.ceil(rows / sub[1]) * (sub[0] * sub[1] + 2) : rawRow * rows;
    const at = offsets[i], n = counts[i] === undefined ? (comp === 1 ? size : file.buffer.byteLength - at) : counts[i];
    if (!at || !n) continue; // sparse file: this block was never written
    try {
      if (at >= file.buffer.byteLength) throw new Error("Het bestand is afgekapt.");
      let src = new Uint8Array(file.buffer, at, Math.min(n, file.buffer.byteLength - at));
      if (flip) src = src.map((x) => REVERSED[x]);
      let part, raw = null;
      if (comp <= 4 && comp > 1) part = unFax(src, cw, rows, comp, ifd.get(292, 0));
      else if (jpeg) part = unJpeg(src, tables, photo === 6);
      else if (comp === 50001) part = await unWebp(src);
      else if (comp === 1) raw = src;
      else if (comp === 5) raw = unLzw(src, size);
      else if (comp === 32773) raw = unpackBits(src, size);
      else if (comp === 50000) raw = fzstd.decompress(src);
      else raw = inflate(src, size);
      if (raw) {
        if (raw.length < size) damaged++;
        part = packedYcc
          ? { data: unpackYcc(raw, cw, rows, sub[0], sub[1]), w: cw, h: rows }
          : { data: toSamples(raw, cw * cspp, rows, cspp, bps, format, predictor, file.le), w: cw, h: rows };
      }
      if (part.damaged) damaged++;
      const ps = part.spp || cspp; // samples per pixel actually present in this block
      if (!data) {
        if (!planar) outSpp = Math.min(ps, spp);
        data = new part.data.constructor(w * h * outSpp);
      }
      const x0 = tx * cw, y0 = ty * ch, cols = Math.min(part.w, w - x0), lines = Math.min(part.h, rows, h - y0);
      if (planar || ps !== outSpp) {
        const c = Math.min(ps, outSpp);
        for (let y = 0; y < lines; y++) for (let x = 0, s = y * part.w * ps, d = ((y0 + y) * w + x0) * outSpp + p; x < cols; x++, s += ps, d += outSpp)
          for (let k = 0; k < (planar ? 1 : c); k++) data[d + k] = part.data[s + k];
      } else for (let y = 0; y < lines; y++)
        data.set(part.data.subarray(y * part.w * ps, (y * part.w + cols) * ps), ((y0 + y) * w + x0) * outSpp);
    } catch (e) {
      damaged++;
      first = first || e;
    }
    if (++done % 16 === 0) progress(done / total);
  }
  if (!data) throw first || new Error("Deze pagina bevat geen beeldgegevens.");
  const rgbNow = photo === 6 && (jpeg || comp === 50001);
  return finish(ifd, { w, h, data, spp: outSpp, photo: rgbNow ? 2 : photo, bps: jpeg || comp === 50001 ? 8 : bps, format, damaged });
}

/** Converts palette, CMYK, Lab and YCbCr to RGB; leaves grey and RGB samples untouched. */
function finish(ifd, { w, h, data, spp, photo, bps, format, damaged }) {
  const n = w * h, extra = ifd.all(338) || [];
  const full = format === 3 ? 1 : 2 ** (format === 2 ? bps - 1 : bps) - 1;
  const img = { w, h, data, spp, rgb: false, alpha: -1, premultiplied: false, bands: 1, full, float: format === 3, signed: format === 2, bps, invert: photo === 0, nodata: undefined, damaged };
  const colours = photo === 5 ? Math.min(4, spp) : [2, 6, 8, 9, 10, 34892].includes(photo) && spp >= 3 ? 3 : 1;
  const at = extra.findIndex((e) => e === 1 || e === 2);
  if (at >= 0 && colours + at < spp && photo !== 3) { img.alpha = colours + at; img.premultiplied = extra[at] === 1; }

  const convert = (fn) => { // fn(source index, output, output index)
    const keep = img.alpha >= 0, os = keep ? 4 : 3, out = new Uint8ClampedArray(n * os);
    for (let i = 0, s = 0, d = 0; i < n; i++, s += spp, d += os) {
      fn(s, out, d);
      if (keep) out[d + 3] = (data[s + img.alpha] / full) * 255;
    }
    Object.assign(img, { data: out, spp: os, rgb: true, full: 255, float: false, signed: false, bps: 8, alpha: keep ? 3 : -1, converted: true });
  };

  if (photo === 3) {
    const map = ifd.all(320);
    if (!map || map.length < 3) throw new Error("Het kleurenpalet ontbreekt.");
    const size = map.length / 3, shift = map.some((v) => v > 255) ? 8 : 0;
    convert((s, o, d) => { const c = Math.min(data[s], size - 1); o[d] = map[c] >> shift; o[d + 1] = map[c + size] >> shift; o[d + 2] = map[c + 2 * size] >> shift; });
  } else if (photo === 5 && spp >= 4) {
    // Polynomial approximation of US Web Coated (SWOP), as used by pdf.js; exposed by UTIF under this minified name.
    const quad = new Uint8ClampedArray(n * 4), k = 255 / full;
    for (let i = 0, s = 0; i < n * 4; i += 4, s += spp) for (let c = 0; c < 4; c++) quad[i + c] = data[s + c] * k;
    const rgb = UTIF.JpegDecoder.prototype.U(quad);
    convert((s, o, d) => { const i = (s / spp) * 3; o[d] = rgb[i]; o[d + 1] = rgb[i + 1]; o[d + 2] = rgb[i + 2]; });
  } else if ((photo === 8 || photo === 9 || photo === 10) && spp >= 3) {
    const signed = photo === 8, half = (full + 1) / 2, unit = bps === 16 ? 256 : 1;
    const ab = (v) => (signed ? (v >= half ? v - full - 1 : v) : v - half) / unit;
    const inv = (t) => (t > 6 / 29 ? t * t * t : (t - 4 / 29) * 3 * (6 / 29) ** 2);
    const gamma = (v) => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);
    convert((s, o, d) => {
      const fy = ((data[s] / full) * 100 + 16) / 116;
      const X = 0.9642 * inv(fy + ab(data[s + 1]) / 500), Y = inv(fy), Z = 0.8249 * inv(fy - ab(data[s + 2]) / 200);
      o[d] = gamma(3.1339 * X - 1.6169 * Y - 0.4906 * Z); // D50 white, Bradford adapted to sRGB
      o[d + 1] = gamma(-0.9785 * X + 1.9160 * Y + 0.0333 * Z);
      o[d + 2] = gamma(0.0720 * X - 0.2290 * Y + 1.4057 * Z);
    });
  } else if (photo === 6 && spp >= 3) {
    const [lr, lg, lb] = ifd.all(529) || [0.299, 0.587, 0.114], k = 255 / full;
    const bw = ifd.all(532) || [0, 255, 128, 255, 128, 255];
    const ys = 255 / (bw[1] - bw[0] || 255), bs = 127 / (bw[3] - bw[2] || 127), rs = 127 / (bw[5] - bw[4] || 127);
    convert((s, o, d) => {
      const Y = (data[s] * k - bw[0]) * ys, Cb = (data[s + 1] * k - bw[2]) * bs, Cr = (data[s + 2] * k - bw[4]) * rs;
      const r = Y + Cr * (2 - 2 * lr), b = Y + Cb * (2 - 2 * lb);
      o[d] = r; o[d + 1] = (Y - lr * r - lb * b) / lg; o[d + 2] = b;
    });
  } else {
    img.rgb = (photo === 2 || photo === 34892) && spp >= 3;
    img.bands = img.rgb ? 1 : img.alpha > 0 ? img.alpha : spp;
    const nd = ifd.has(42113) ? ifd.text(42113) : "";
    if (nd && !img.rgb) img.nodata = Number(nd);
  }
  return img;
}

/* ---------- display ---------- */

/** Value range, histogram and default black and white points for one band (or all RGB channels together). */
function measure(img, band) {
  const { data, spp, rgb, full } = img, channels = rgb ? [0, 1, 2] : [band];
  const eight = img.bps <= 8 && !img.signed && !img.float;
  let min = Infinity, max = -Infinity;
  for (const c of channels) for (let i = c; i < data.length; i += spp) {
    const v = data[i];
    if (v === img.nodata || !Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (min > max) { min = 0; max = full; }
  // Use the nominal range when the data fills it reasonably; otherwise (12 bits in 16, heights, ...) stretch to the data.
  const nominal = eight || (img.float ? min >= 0 && max <= 1 : !img.signed && max >= full / 4);
  const lo = nominal ? 0 : min, hi = nominal ? full : max > min ? max : min + 1;
  const bins = new Array(128).fill(0), fine = new Uint32Array(4096);
  const step = spp * Math.max(1, Math.floor(data.length / spp / 1e6));
  let count = 0;
  for (const c of channels) for (let i = c; i < data.length; i += step) {
    const v = data[i];
    if (v === img.nodata || !Number.isFinite(v)) continue;
    const t = (v - lo) / (hi - lo);
    bins[Math.min(127, Math.max(0, Math.floor(t * 128)))]++;
    fine[Math.min(4095, Math.max(0, Math.floor(t * 4096)))]++;
    count++;
  }
  const quantile = (q) => { let s = 0; for (let i = 0; i < 4096; i++) if ((s += fine[i]) > q * count) return i; return 4095; };
  const a = lo + ((hi - lo) * quantile(0.005)) / 4096, b = lo + ((hi - lo) * (quantile(0.995) + 1)) / 4096;
  return { min, max, range: [lo, hi], auto: [a, b], bins };
}

/** Renders one tile of 1024 pixels at zoom level L, where one output pixel covers 2^L by 2^L image pixels. */
function renderTile(img, { L, tx, ty, lo, hi, invert, band }) {
  const { w, h, data, spp, rgb, alpha } = img, B = 1 << L;
  const x0 = tx * TILE * B, y0 = ty * TILE * B;
  const ow = Math.min(TILE, Math.ceil((w - x0) / B)), oh = Math.min(TILE, Math.ceil((h - y0) / B));
  const out = new Uint8ClampedArray(ow * oh * 4), step = Math.max(1, B >> 2);
  const flip = Boolean(invert) !== img.invert, k = 255 / (hi - lo || 1), off = flip ? 255 : 0, mul = flip ? -k : k;
  const tone = (v) => { const t = off + (v - lo) * mul; return t < 0 ? 0 : t > 255 ? 255 : t; };
  const bytes = data.BYTES_PER_ELEMENT, bias = img.signed ? 2 ** (bytes * 8 - 1) : 0;
  const lut = bytes <= 2 && !img.float ? new Float32Array(2 ** (bytes * 8)).map((_, i) => tone(i - bias)) : null;
  const ka = 255 / img.full, c0 = rgb ? 0 : band;
  if (lut && alpha < 0 && img.nodata === undefined) { // opaque integer samples: by far the most common case
    const c1 = rgb ? 1 : c0, c2 = rgb ? 2 : c0, words = new Uint32Array(out.buffer);
    const whole = Uint32Array.from(lut, (t) => Math.round(t * 256));
    for (let oy = 0, o = 0; oy < oh; oy++) {
      const ya = y0 + oy * B, ye = Math.min(h, ya + B);
      for (let ox = 0; ox < ow; ox++) {
        const xa = x0 + ox * B, xe = Math.min(w, xa + B);
        let r = 0, g = 0, b = 0, n = 0;
        for (let y = ya; y < ye; y += step) for (let x = xa, i = (y * w + xa) * spp; x < xe; x += step, i += spp * step) {
          r += whole[data[i + c0] + bias]; g += whole[data[i + c1] + bias]; b += whole[data[i + c2] + bias];
          n++;
        }
        const k = 1 / (n * 256);
        words[o++] = 0xff000000 | ((b * k + 0.5) << 16) | ((g * k + 0.5) << 8) | (r * k + 0.5);
      }
    }
    return { data: out, w: ow, h: oh };
  }
  for (let oy = 0, o = 0; oy < oh; oy++) for (let ox = 0; ox < ow; ox++, o += 4) {
    const xa = x0 + ox * B, ya = y0 + oy * B, xe = Math.min(w, xa + B), ye = Math.min(h, ya + B);
    let r = 0, g = 0, b = 0, a = 0, n = 0;
    for (let y = ya; y < ye; y += step) for (let x = xa, i = (y * w + xa) * spp; x < xe; x += step, i += spp * step) {
      n++;
      const v = data[i + c0];
      if (v !== v || v === img.nodata) continue;
      const q = alpha < 0 ? 255 : Math.min(255, Math.max(0, data[i + alpha] * ka));
      const f = img.premultiplied ? (q ? 255 : 0) : q; // colour weight: premultiplied samples already carry their alpha
      const t = lut ? lut[v + bias] : tone(v);
      r += t * f;
      if (rgb) { g += (lut ? lut[data[i + 1] + bias] : tone(data[i + 1])) * f; b += (lut ? lut[data[i + 2] + bias] : tone(data[i + 2])) * f; }
      a += q;
    }
    if (!a) continue;
    out[o] = r / a; out[o + 1] = rgb ? g / a : r / a; out[o + 2] = rgb ? b / a : r / a; out[o + 3] = a / n;
  }
  return { data: out, w: ow, h: oh };
}

/* ---------- metadata ---------- */

function describe(file, ifd) {
  const W = ifd.get(256), H = ifd.get(257), xr = ifd.get(282), yr = ifd.get(283), unit = ifd.get(296, 2);
  const f = (n, d = 1) => n.toLocaleString("nl-NL", { maximumFractionDigits: d });
  const bps = ifd.get(258, 1), spp = ifd.get(277, 1), fmt = { 1: "", 2: " met teken", 3: " drijvende komma" }[ifd.get(339, 1)] || "";
  const rows = [
    ["Afmetingen", `${f(W)} × ${f(H)} pixels${W * H >= 1e5 ? ` (${f((W * H) / 1e6)} megapixel)` : ""}`],
    ["Kleurmodel", PHOTOMETRIC[ifd.get(262, 1)] || `Code ${ifd.get(262)}`],
    ["Kanalen", `${spp} × ${bps} bits${fmt}`],
    ["Compressie", COMPRESSION[ifd.get(259, 1)] || `Code ${ifd.get(259)}`],
  ];
  const valid = xr > 1 && yr > 1 && Number.isFinite(xr) && Number.isFinite(yr) && unit !== 1;
  if (valid) {
    const cm = unit === 3 ? 1 : 2.54, name = unit === 3 ? "pixels per cm" : "dpi";
    rows.push(["Resolutie", xr === yr ? `${f(xr)} ${name}` : `${f(xr)} × ${f(yr)} ${name}`]);
    rows.push(["Afdrukformaat", `${f((W / xr) * cm)} × ${f((H / yr) * cm)} cm`]);
  }
  rows.push(["Opbouw", ifd.has(322) ? `Tegels van ${ifd.get(322)} × ${ifd.get(323)}` : `Stroken van ${f(Math.min(H, ifd.get(278, H)))} regels`]);
  rows.push(["Bytevolgorde", (file.le ? "Little endian" : "Big endian") + (file.big ? ", BigTIFF" : "")]);
  const camera = [ifd.text(271), ifd.text(272)].filter(Boolean).join(" ");
  let exif = null;
  try { if (ifd.has(34665)) exif = readIfd(file, ifd.get(34665)); } catch (e) { /* optional block */ }
  const both = (t) => ifd.text(t) || (exif ? exif.text(t) : "");
  for (const [k, val] of [["Paginanaam", ifd.text(285)], ["Documentnaam", ifd.text(269)], ["Omschrijving", ifd.text(270)], ["Datum", both(36867) || ifd.text(306)], ["Camera", camera], ["Software", ifd.text(305)], ["Maker", ifd.text(315)], ["Copyright", ifd.text(33432)]])
    if (val) rows.push([k, val.length > 600 ? val.slice(0, 600) + "…" : val]);
  if (ifd.has(34675)) rows.push(["Kleurprofiel", "ICC profiel aanwezig, niet toegepast"]);

  const tags = [];
  for (const d of [ifd, exif]) if (d) for (const [tag, e] of d.entries) {
    let val;
    if (e.type === 2) val = d.text(tag);
    else if (e.type === 7 && e.count > 8) val = `${f(e.count)} bytes`;
    else { val = d.all(tag, 8).map((x) => f(x, 6)).join("  "); if (e.count > 8) val += ` … (${f(e.count)} waarden)`; }
    tags.push([tag, TAGS[tag] || "Onbekend", val.length > 300 ? val.slice(0, 300) + "…" : val]);
  }
  const ratio = valid && xr !== yr && xr / yr < 4 && yr / xr < 4 ? xr / yr : 1;
  return { w: W, h: H, orientation: ifd.get(274, 1), ratio, reduced: (ifd.get(254, 0) & 1) === 1, rows, tags };
}

/* ---------- worker interface ---------- */

function createService(post) {
  const files = new Map(), cache = new Map(); // cache: decoded pages, least recently used first
  const BUDGET = 700e6;
  const page = (m) => {
    const key = `${m.doc}:${m.page}`;
    let p = cache.get(key);
    if (p) { cache.delete(key); cache.set(key, p); return p; }
    const file = files.get(m.doc);
    if (!file) return Promise.reject(new Error("Dit bestand is gesloten."));
    p = decodePage(file, file.pages[m.page], (part) => post({ progress: part, doc: m.doc, page: m.page }));
    cache.set(key, p);
    p.then((img) => {
      p.size = img.data.byteLength;
      let sum = 0;
      for (const q of cache.values()) sum += q.size || 0;
      for (const [k, q] of cache) { if (sum <= BUDGET) break; if (q !== p && q.size) { sum -= q.size; cache.delete(k); } }
    }, () => cache.delete(key));
    return p;
  };
  const bitmap = (t) => createImageBitmap(new ImageData(t.data, t.w, t.h));
  const ops = {
    async open(m) {
      const file = openTiff(m.buffer);
      files.set(m.doc, file);
      return file.pages.map((p) => describe(file, p));
    },
    close(m) {
      files.delete(m.doc);
      for (const k of cache.keys()) if (k.startsWith(m.doc + ":")) cache.delete(k);
    },
    async load(m) {
      const img = await page(m);
      return { ...measure(img, m.band), rgb: img.rgb, bands: img.bands, alpha: img.alpha >= 0 || img.nodata !== undefined || img.float, integer: !img.float, damaged: img.damaged };
    },
    async tile(m) { return bitmap(renderTile(await page(m), m)); },
    async thumb(m) {
      const img = await page(m), L = Math.max(0, Math.ceil(Math.log2(Math.max(img.w, img.h) / 240)));
      const [lo, hi] = measure(img, 0).range;
      return bitmap(renderTile(img, { L, tx: 0, ty: 0, lo, hi, band: 0 }));
    },
    async pixel(m) {
      const img = await page(m);
      if (m.x < 0 || m.y < 0 || m.x >= img.w || m.y >= img.h) return null;
      const i = (m.y * img.w + m.x) * img.spp;
      return Array.from(img.data.subarray(i, i + img.spp));
    },
  };
  return async (m) => {
    try {
      const result = await ops[m.op](m);
      post({ id: m.id, result }, typeof ImageBitmap !== "undefined" && result instanceof ImageBitmap ? [result] : []);
    } catch (e) {
      const memory = e instanceof RangeError;
      post({ id: m.id, error: memory ? "Deze pagina is te groot voor het geheugen van de browser." : e.message || String(e) });
    }
  };
}

if (typeof importScripts === "function") {
  const serve = createService((m, transfer = []) => self.postMessage(m, transfer));
  self.onmessage = (e) => serve(e.data);
}

"""Self-contained HTML recap of an analyzed video: chapters, summary, clickable scene collage, full transcript.

Pure rendering (no models), so it can be checked locally. Print it from a browser for a PDF.
"""

from __future__ import annotations

import bisect
import json
import re
from html import escape
from pathlib import Path
from typing import Any

from utils import format_timestamp

_CSS = """
:root{color-scheme:light dark;--bg:#fbfbfa;--card:#fff;--ink:#1a1c20;--mut:#6b7078;--line:#e6e6e3;--soft:#f1f1ee;--acc:#2f6fed}
@media(prefers-color-scheme:dark){:root{--bg:#111214;--card:#18191c;--ink:#e9e9eb;--mut:#9a9ea6;--line:#2a2c30;--soft:#1f2124;--acc:#7aa2ff}}
*{box-sizing:border-box;min-width:0}
html{scroll-behavior:smooth;scroll-padding-top:16px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:960px;margin:0 auto;padding:56px 24px 96px}
a{color:inherit;text-decoration:none}
h1{font-size:clamp(26px,4vw,36px);line-height:1.15;letter-spacing:-.02em;margin:6px 0 10px}
h2{font-size:22px;line-height:1.25;letter-spacing:-.01em;margin:0}
.mut{color:var(--mut);font-size:14px}
.eyebrow{color:var(--mut);font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase}
.t{color:var(--mut);font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
a.t:hover{color:var(--acc)}
.btn{display:inline-flex;align-items:center;gap:6px;font:inherit;font-size:14px;padding:7px 14px;border:1px solid var(--line);border-radius:999px;background:var(--card);color:inherit;cursor:pointer}
.btn:hover{border-color:var(--mut)}
.stats{display:flex;flex-wrap:wrap;gap:8px 20px;margin:18px 0 0;padding:0;list-style:none;font-size:14px;color:var(--mut)}
.stats b{color:var(--ink);font-weight:600}
.bar{display:flex;height:10px;gap:2px;margin:36px 0 10px;border-radius:5px;overflow:hidden}
.bar a{background:var(--line);transition:background .15s}
.bar a:nth-child(odd){background:color-mix(in srgb,var(--mut) 45%,var(--line))}
.bar a:hover{background:var(--acc)}
.toc{list-style:none;margin:0;padding:0;columns:2 300px;column-gap:32px}
.toc a{display:flex;gap:12px;align-items:baseline;padding:6px 0;border-bottom:1px solid var(--line);break-inside:avoid}
.toc a:hover span:nth-child(2){color:var(--acc)}
.toc span:nth-child(2){flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.n{color:var(--mut);font-size:13px;font-variant-numeric:tabular-nums;font-weight:600}
section{margin-top:64px}
.ch{display:flex;gap:14px;align-items:baseline;padding-bottom:14px;border-bottom:1px solid var(--line);margin-bottom:18px}
.ch .n{font-size:15px}
.sum{max-width:68ch;margin:0 0 22px;padding:0;list-style:none}
.sum li{display:grid;grid-template-columns:52px 1fr;gap:10px;margin:8px 0}.sum .t{padding-top:3px}
p.sum{font-size:17px}
.spk{font-size:12px;font-weight:700;margin-right:6px}
.hint{margin:0 0 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(168px,1fr));gap:10px;margin:0 0 18px}
.grid button{all:unset;cursor:pointer;position:relative;display:block;border-radius:8px;overflow:hidden;background:var(--soft)}
.grid button:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.grid img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;transition:transform .25s,opacity .25s}
.grid button:hover img{transform:scale(1.04);opacity:.9}
.grid .t{position:absolute;left:6px;bottom:6px;padding:1px 6px;border-radius:4px;background:rgba(0,0,0,.62);color:#fff;font-size:12px}
details{max-width:68ch}
summary{cursor:pointer;list-style:none;display:inline-flex}
summary::-webkit-details-marker{display:none}
summary .btn::before{content:"▸";color:var(--mut)}
details[open] summary .btn::before{content:"▾"}
.tr{margin-top:14px;border-left:2px solid var(--line);padding-left:16px}
.tr p{display:grid;grid-template-columns:52px 1fr;gap:10px;margin:0;padding:3px 0;font-size:15px}
.tr p.new{margin-top:10px}
.tr .t{padding-top:2px}
footer{margin-top:72px;padding-top:18px;border-top:1px solid var(--line);display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px}
.top{position:fixed;right:20px;bottom:20px;box-shadow:0 2px 10px rgba(0,0,0,.12)}
dialog{border:0;padding:0;width:min(1100px,96vw);max-height:92vh;background:var(--card);color:var(--ink);border-radius:14px;overflow:hidden}
dialog::backdrop{background:rgba(10,10,12,.78)}
.dv{display:grid;grid-template-columns:3fr 2fr;grid-template-rows:minmax(0,1fr);flex:1;min-height:0}
dialog[open]{display:flex;flex-direction:column}
.dv figure{margin:0;background:#000;display:flex;align-items:center}
.dv img{display:block;width:100%;max-height:100%;object-fit:contain}
.info{padding:18px 22px;overflow:auto}
.info .top-row{display:flex;justify-content:space-between;gap:12px;align-items:center}
.info h3{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);font-weight:600;margin:18px 0 4px}
.info p{margin:0;white-space:pre-wrap}
.info .sp p{display:grid;grid-template-columns:44px 1fr;gap:8px;white-space:normal;padding:2px 0;font-size:15px}
.dn{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:12px 16px;border-top:1px solid var(--line)}
#x{all:unset;cursor:pointer;font-size:20px;line-height:1;padding:4px 8px;border-radius:6px;color:var(--mut)}
#x:hover{background:var(--soft);color:var(--ink)}
@media(max-width:760px){main{padding:32px 16px 80px}.dv{display:block;overflow:auto}.dv img{max-height:40vh}.info{overflow:visible}.grid{grid-template-columns:repeat(2,1fr)}.kbd{display:none}}
@media print{.top,dialog,summary,.hint{display:none}body{background:#fff}section{break-inside:auto}.ch{break-after:avoid}.grid{grid-template-columns:repeat(4,1fr)}.grid img{transform:none!important}}
"""

_JS = """
{
const S=JSON.parse(document.getElementById('scenes').textContent),d=document.getElementById('d'),q=s=>d.querySelector(s);let i=0;
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
const show=n=>{i=(n+S.length)%S.length;const s=S[i];
q('img').src=document.querySelector(`[data-i="${i}"] img`).src;
q('[data-k=pos]').textContent=`Adegan ${i+1} dari ${S.length} · ${s.waktu}`;q('[data-k=bab]').textContent=s.bab;
for(const k of['layar','visual']){const e=q(`[data-k=${k}]`);e.textContent=s[k]||'';e.parentElement.hidden=!s[k]}
const sp=q('[data-k=ucapan]');sp.replaceChildren(...s.ucapan.map(([w,who,c,txt])=>{const p=el('p');p.append(el('span','t',w));
const b=el('span');if(who){const k=el('span','spk',who);k.style.color=c;b.append(k)}b.append(txt);p.append(b);return p}));sp.parentElement.hidden=!s.ucapan.length;
const a=q('[data-k=at]');a.hidden=!s.at;if(s.at)a.href=s.at;
q('.info').scrollTop=0;if(!d.open)d.showModal()};
document.addEventListener('click',e=>{const b=e.target.closest('button[data-i]');if(b)show(+b.dataset.i)});
d.addEventListener('click',e=>{if(e.target===d)d.close()});
q('#prev').onclick=()=>show(i-1);q('#next').onclick=()=>show(i+1);q('#x').onclick=()=>d.close();
d.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')show(i-1);if(e.key==='ArrowRight')show(i+1)});
let x0=null;d.addEventListener('touchstart',e=>{x0=e.touches[0].clientX},{passive:true});
d.addEventListener('touchend',e=>{if(x0==null)return;const dx=e.changedTouches[0].clientX-x0;x0=null;if(Math.abs(dx)>60)show(i+(dx<0?1:-1))});
addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(x=>x.open=true));
}
"""

_PALETTE = ("#2f6fed", "#d9730d", "#0f9d6b", "#d6336c", "#7c4dff", "#0b8fa8", "#8a8f12", "#b5512c")
_INTI = re.compile(r"^\[(\d+:\d\d(?::\d\d)?)\]\s*(?:(S\d+):\s*)?(.*)$")


def _seek(url: str, sec: float) -> str:
    """Link that opens the source at `sec`; only for players known to honour ?t=."""
    if "youtube.com/watch" in url or "youtu.be/" in url:
        return f"{url}{'&' if '?' in url else '?'}t={int(sec)}s"
    return ""


def _span(sec: float) -> str:
    return f"{round(sec)} detik" if sec < 60 else f"{round(sec / 60)} menit"


def build(result: dict[str, Any], chapters: list[dict[str, Any]]) -> str:
    """chapters: [{"mulai": sec, "judul"?: str, "ringkasan"?: str, "inti"?: [lines]}], sorted by start."""
    meta = result.get("metadata", {})
    url = meta.get("url") or ""
    duration = float(meta.get("durasi_detik") or 0)
    segments = result.get("transkrip_lengkap") or []
    images = {round(g["detik"], 1): g["base64"] for g in result.get("gambar_adegan") or []}
    scenes = [s for s in result.get("timeline") or [] if round(s.get("detik", -1), 1) in images]
    starts = [float(c.get("mulai", 0)) for c in chapters] or [0.0]
    ends = starts[1:] + [max(duration, segments[-1]["end"] if segments else 0, starts[-1])]
    names = [c.get("judul") or f"Bab {i + 1}" for i, c in enumerate(chapters)] or ["Seluruh video"]

    speakers = sorted({s["pembicara"] for s in segments if s.get("pembicara")}, key=lambda x: (len(x), x))
    color = {sp: _PALETTE[n % len(_PALETTE)] for n, sp in enumerate(speakers)}

    def tlink(sec: float, label: str | None = None) -> str:
        label = label or format_timestamp(sec)
        href = _seek(url, sec)
        return (f'<a class=t href="{escape(href)}" target=_blank rel=noopener title="Tonton dari {label}">{label}</a>'
                if href else f"<span class=t>{label}</span>")

    def who(sp: str | None) -> str:
        return f'<b class=spk style="color:{color[sp]}">{escape(sp)}</b>' if sp in color else ""

    scene_data, per_chapter = [], [[] for _ in starts]
    for n, s in enumerate(scenes):
        t = float(s["detik"])
        nxt = float(scenes[n + 1]["detik"]) if n + 1 < len(scenes) else ends[-1] + 1
        ci = max(0, bisect.bisect_right(starts, t) - 1)
        layar = s.get("teks_layar", "")
        scene_data.append({
            "waktu": s["waktu"],
            "bab": f"{ci + 1:02d} · {names[ci]}",
            "layar": "" if layar.startswith("(sama") else layar.replace(" | ", "\n"),
            "visual": s.get("deskripsi_visual", ""),
            # Overlap, not start: a 27 s Whisper segment that began in the previous scene is still heard here.
            "ucapan": [[format_timestamp(g["start"]), g.get("pembicara") or "", color.get(g.get("pembicara"), ""), g["text"]]
                       for g in segments if g["start"] < nxt and g.get("end", g["start"]) > t],
            "at": _seek(url, t),
        })
        per_chapter[ci].append((n, s["waktu"], images[round(t, 1)]))

    title = meta.get("judul") or url or "Video"
    by = " · ".join(x for x in (meta.get("uploader"), meta.get("tanggal_unggah")) if x)
    stats = [(format_timestamp(duration or ends[-1]), "durasi"), (len(names), "bab"), (len(scene_data), "adegan")]
    if speakers:
        stats.append((len(speakers), "pembicara"))
    out = [f'<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f"<title>Rekap · {escape(title)}</title><style>{_CSS}</style></head><body><main>",
           f'<header id="top"><div class=eyebrow>Rekap video</div><h1>{escape(title)}</h1>'
           + (f"<div class=mut>{escape(by)}</div>" if by else "")
           + "<ul class=stats>" + "".join(f"<li><b>{v}</b> {k}</li>" for v, k in stats) + "</ul>"
           + (f'<p><a class=btn href="{escape(url if url.startswith("http") else Path(url).as_uri())}" target=_blank rel=noopener>▶ Tonton video asli</a></p>' if url else "")]
    if len(names) > 1:
        out.append('<nav aria-label="Daftar bab"><div class=bar>' + "".join(
            f'<a href="#bab{i + 1}" style="flex:{max(hi - lo, 1):.0f}" title="{i + 1:02d} · {escape(n)} ({format_timestamp(lo)})"></a>'
            for i, (n, lo, hi) in enumerate(zip(names, starts, ends))
        ) + "</div><ol class=toc>" + "".join(
            f'<li><a href="#bab{i + 1}"><span class=n>{i + 1:02d}</span><span>{escape(n)}</span><span class=t>{format_timestamp(starts[i])}</span></a></li>'
            for i, n in enumerate(names)
        ) + "</ol></nav>")
    out.append("</header>")

    for i, (lo, hi) in enumerate(zip(starts, ends)):
        c = chapters[i] if i < len(chapters) else {}
        out.append(f'<section id="bab{i + 1}"><div class=ch><span class=n>{i + 1:02d}</span><div><h2>{escape(names[i])}</h2>'
                   f'<div class=mut>{tlink(lo)} – {format_timestamp(hi)} · {_span(hi - lo)}</div></div></div>')
        if c.get("ringkasan"):
            out.append(f'<p class="sum">{escape(c["ringkasan"])}</p>')
        elif c.get("inti"):
            items = []
            for x in c["inti"]:
                m = _INTI.match(x)
                if m:
                    mm = m.group(1).split(":")
                    sec = sum(int(v) * 60 ** k for k, v in enumerate(reversed(mm)))
                    items.append(f"<li>{tlink(sec, m.group(1))}<span>{who(m.group(2))}{escape(m.group(3))}</span></li>")
                else:
                    items.append(f"<li><span>{escape(x)}</span></li>")
            out.append('<ul class="sum">' + "".join(items) + "</ul>")
        if per_chapter[i]:
            out.append(f'<p class="mut hint">{len(per_chapter[i])} adegan · klik foto untuk detail</p><div class="grid">' + "".join(
                f'<button data-i="{n}" aria-label="Detail adegan {w}"><img src="{img}" alt="" loading="lazy"><span class=t>{w}</span></button>'
                for n, w, img in per_chapter[i]
            ) + "</div>")
        lines = [s for s in segments if lo <= s["start"] < hi]
        if lines:
            rows, prev = [], object()
            for s in lines:
                sp = s.get("pembicara")
                head = sp != prev and sp is not None
                rows.append(f'<p{" class=new" if head and rows else ""}>{tlink(s["start"])}<span>{who(sp) if head else ""}{escape(s["text"])}</span></p>')
                prev = sp
            out.append(f'<details><summary><span class=btn>Transkrip lengkap · {len(lines)} baris</span></summary>'
                       f'<div class=tr>{"".join(rows)}</div></details>')
        out.append("</section>")

    data = json.dumps(scene_data, ensure_ascii=False).replace("</", "<\\/")
    made = meta.get("dianalisis_pada")
    out.append(f"<footer class=mut><span>Akhir video · {format_timestamp(ends[-1])}</span>"
               f"<span>Rekap otomatis videocontext_mcp{' · ' + escape(made) if made else ''}</span></footer></main>"
               '<a class="btn top" href="#top">↑ Daftar bab</a>'
               '<dialog id="d" aria-label="Detail adegan"><div class=dv><figure><img alt=""></figure><div class=info>'
               '<div class=top-row><b data-k="pos"></b><button id="x" aria-label="Tutup">✕</button></div><div class=mut data-k="bab"></div>'
               '<div hidden><h3>Teks di layar</h3><p data-k="layar"></p></div>'
               '<div hidden><h3>Yang terlihat</h3><p data-k="visual"></p></div>'
               '<div hidden><h3>Yang diucapkan</h3><div class=sp data-k="ucapan"></div></div>'
               '<p><br><a class=btn data-k="at" target=_blank rel=noopener hidden>▶ Tonton dari sini</a></p></div></div>'
               '<div class=dn><button class=btn id="prev">← Sebelumnya</button><span class="mut kbd">← → untuk pindah · Esc untuk tutup</span>'
               '<button class=btn id="next">Berikutnya →</button></div></dialog>'
               f'<script type="application/json" id="scenes">{data}</script>'
               f"<script>{_JS}</script></body></html>")
    return "".join(out)

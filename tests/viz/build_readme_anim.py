"""Build the dark, animated README figures (output: documents/thesis/images/readme/ciai-mechanism-anim.svg).

Warm dark theme of the author's visual-figure-style (replaces the earlier slate + cyan look):
flat charcoal card, cream lines, and each element takes its role colour when its step arrives
(peach = the CIAI contribution, mint = model outputs, lavender = losses, cream = shared parts).
Motion is CSS keyframes and SMIL only, so it plays inside a GitHub <img>.

Usage, from the repo root:  python tests/viz/build_readme_anim.py
"""
import base64
import io
import math
import os
import re
import sys

FONT = '-apple-system, &quot;Segoe UI&quot;, system-ui, Roboto, Helvetica, Arial, sans-serif'
BG = '#242321'            # warm charcoal card (flat, no gradient)
CREAM = '#F7F3ED'         # text, drawn edges, lit outline of shared parts
CREAM2 = '#BDB5AC'        # secondary text
DOT = '#F8B79B'           # travelling dots (peach)
IDLE_STROKE = '#5A5550'   # opaque; no translucent strokes in this style
NODE_FILL = '#2F2D2A'
NODE_FILL_ON = '#3A3734'
# Lit state per role: a dark tint of the role pastel as fill (cream labels stay readable)
# and the pastel itself as outline.
ROLE_ON = {
    'neutral': {'fill': '#3A3734', 'stroke': CREAM},
    'peach': {'fill': '#4A3328', 'stroke': '#F8B79B'},
    'mint': {'fill': '#26392F', 'stroke': '#A7DFC1'},
    'lavender': {'fill': '#36304A', 'stroke': '#D9CBEF'},
}


def f(v):
    """Short number formatting for SVG attributes."""
    v = round(v, 2)
    return str(int(v)) if v == int(v) else ('%g' % v)


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


class Anim:
    """Collects per-element keyframes on one shared loop of L seconds."""

    def __init__(self, loop):
        self.L = loop
        self.css = []
        self.final = []
        self.n = 0

    def _name(self):
        self.n += 1
        return 'k%d' % self.n

    def keyframes(self, frames, final):
        """frames: list of (time_s, {prop: value}). Returns a class name to put on the element."""
        name = self._name()
        frames = sorted(frames, key=lambda fr: fr[0])
        if frames[0][0] > 0:
            frames.insert(0, (0, frames[0][1]))
        if frames[-1][0] < self.L:
            frames.append((self.L, frames[-1][1]))
        body = []
        for t, props in frames:
            if t < 0 or t > self.L:
                raise ValueError('keyframe time %.2f outside loop %.2f' % (t, self.L))
            pct = '%.2f%%' % (100.0 * t / self.L)
            body.append('%s{%s}' % (pct, ';'.join('%s:%s' % kv for kv in props.items())))
        self.css.append('@keyframes %s{%s}' % (name, ''.join(body)))
        self.css.append('.%s{animation:%s %ss linear infinite}' % (name, name, f(self.L)))
        self.final.append('.%s{%s}' % (name, ';'.join('%s:%s' % kv for kv in final.items())))
        return name

    def hold_end(self):
        """Everything lit holds until this time, then fades back to idle before the loop restarts."""
        return self.L - 0.8, self.L - 0.25

    def light(self, t, idle, on):
        """Switch from idle to on at time t (0.2 s ramp), hold, reset at the loop end."""
        h0, h1 = self.hold_end()
        return self.keyframes([(0, idle), (t, idle), (t + 0.2, on), (h0, on), (h1, idle)], on)

    def draw(self, t0, t1):
        """Draw a path in between t0 and t1 (path uses pathLength=100)."""
        h0, h1 = self.hold_end()
        return self.keyframes([
            (0, {'stroke-dashoffset': '100', 'opacity': '1'}),
            (t0, {'stroke-dashoffset': '100', 'opacity': '1'}),
            (t1, {'stroke-dashoffset': '0', 'opacity': '1'}),
            (h0, {'stroke-dashoffset': '0', 'opacity': '1'}),
            (h1, {'stroke-dashoffset': '0', 'opacity': '0'}),
            (h1 + 0.01, {'stroke-dashoffset': '100', 'opacity': '0'}),
        ], {'stroke-dashoffset': '0', 'opacity': '1'})

    def dot(self, d, t0, t1, r=5):
        """A dot that travels path d between t0 and t1 (SMIL, so it plays inside <img>)."""
        a, b = t0 / self.L, t1 / self.L
        if not (0 < a < b < 1):
            raise ValueError('dot window %.2f-%.2f outside loop %.2f' % (t0, t1, self.L))
        L = f(self.L)
        return ('<circle class="dot" r="%s" fill="%s">'
                '<animateMotion path="%s" dur="%ss" repeatCount="indefinite" calcMode="linear" '
                'keyPoints="0;0;1;1" keyTimes="0;%.4f;%.4f;1"/>'
                '<animate attributeName="opacity" values="0;1;0" keyTimes="0;%.4f;%.4f" '
                'dur="%ss" calcMode="discrete" repeatCount="indefinite"/></circle>'
                % (r, DOT, d, L, a, b, a, b, L))

    def style(self):
        return ('\n'.join(self.css) + '\n@media (prefers-reduced-motion: reduce){'
                '*{animation:none !important}.dot{display:none}' + ''.join(
                    s.replace('{', '{', 1).replace('}', ' !important}').replace(';', ' !important;')
                    for s in self.final) + '}')


BASE_CSS = (
    'text{font-family:%s}'
    '.t16{font-size:16px;font-weight:400;fill:%s}'
    '.b16{font-size:16px;font-weight:700;fill:%s}'
    '.n16{font-size:16px;font-weight:400;fill:%s}'
    '.m13{font-size:13px;font-weight:400;fill:%s}'
    '.box{fill:%s;stroke:%s;stroke-width:1.5}'
    '.dash{stroke-dasharray:6 5}'
    '.edge{fill:none;stroke:%s;stroke-width:1.5}'
    '.lit{fill:none;stroke:%s;stroke-width:2;stroke-dasharray:100 101;stroke-dashoffset:100}'
    '.ink{fill:none;stroke:%s;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}'
) % (FONT, CREAM, CREAM, CREAM, CREAM2, NODE_FILL, IDLE_STROKE, IDLE_STROKE, CREAM, CREAM)

NODE_IDLE = {'fill': NODE_FILL, 'stroke': IDLE_STROKE}
NODE_ON = ROLE_ON['neutral']


def card(w, h):
    return ('<defs>'
            '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
            'markerUnits="userSpaceOnUse" orient="auto"><path d="M1 1 L9 5 L1 9" fill="none" '
            'stroke="#8C857D" stroke-width="1.5"/></marker></defs>'
            '<rect x="0.5" y="0.5" width="%s" height="%s" rx="16" fill="%s" '
            'stroke="#3A3734" stroke-width="1"/>' % (f(w - 1), f(h - 1), BG))


def svg_doc(w, h, title, desc, anim, body):
    out = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" '
           'role="img" aria-labelledby="ttl dsc">\n<title id="ttl">%s</title>\n<desc id="dsc">%s</desc>\n'
           '<style>\n%s\n%s\n</style>\n%s\n%s\n</svg>\n'
           % (w, h, w, h, esc(title), esc(desc), BASE_CSS, anim.style(), card(w, h), '\n'.join(body)))
    # README files must stay plain ASCII (Khang's rule); fail loudly instead of writing junk.
    try:
        out.encode('ascii')
    except UnicodeEncodeError as e:
        raise SystemExit('non-ASCII character in output: %s' % e)
    return out


def text(x, y, s, cls, anchor='start', extra=''):
    return '<text x="%s" y="%s" class="%s" text-anchor="%s"%s>%s</text>' % (f(x), f(y), cls, anchor, extra, esc(s))


def write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='ascii', newline='\n') as fh:
        fh.write(content)
    size = os.path.getsize(path)
    print('%s  %d bytes' % (path, size))


# light palette of make_diagrams.py -> warm dark palette (visual-figure-style)
PALETTE = {
    '#ffffff': NODE_FILL,        # cards, quantizer boxes, the "+" node
    '#172033': CREAM,            # titles
    '#475467': CREAM2,           # arrows and secondary text
    '#d9e0e8': IDLE_STROKE,      # thumbnail frames
    '#1677ff': '#F8B79B',        # learned stream (peach, was cyan)
    '#eaf3ff': '#4A3328',
    '#d3e4ff': '#36304A',        # TextMAE LIC fill (kept distinct from MAE)
    '#0b4fbf': '#D9CBEF',        # TextMAE LIC stroke
    '#b9d6ff': '#26392F',        # shaded context slices
    '#b7791f': '#F7E4A1',        # JPEG / entropy-coded stream
    '#f6e3bd': '#4A4128',
}
HEX = re.compile(r'(?<![&\w])#[0-9a-fA-F]{6}\b')


def restyle(svg):
    """Recolour a light diagram and swap its white background for the dark card."""
    m = re.search(r'viewBox="([\d.\s-]+)"', svg)
    if not m:
        raise SystemExit('restyle: no viewBox found')
    vx, vy, vw, vh = [float(v) for v in m.group(1).split()]
    bg = re.search(r'<rect (?:x="0" y="0" |y="%s" )?width="%s" height="[\d.]+" fill="#ffffff"/>'
                   % (f(vy), f(vw)), svg)
    if not bg:
        raise SystemExit('restyle: background rect not found')
    cardsvg = card(vw, vh)
    if vx or vy:
        cardsvg = '<g transform="translate(%s %s)">%s</g>' % (f(vx), f(vy), cardsvg)
    svg = svg[:bg.start()] + '@@CARD@@' + svg[bg.end():]

    unknown = set()

    def sub(mo):
        c = mo.group(0).lower()
        if c not in PALETTE:
            unknown.add(c)
            return c
        return PALETTE[c]
    svg = HEX.sub(sub, svg)
    if unknown:
        raise SystemExit('restyle: colours without a dark mapping: %s' % sorted(unknown))
    return svg.replace('@@CARD@@', cardsvg)


def add_motion(svg, plan, loop, desc_note=None):
    """plan: list of (kind, key, t0[, t1]).
    kind 'edge': key = start of a path d; the edge lights and a dot runs it between t0 and t1.
    kind 'node': key = regex of a <rect ...> or <circle ...> start tag; its stroke turns cyan at t0.
    kind 'image': key = regex of an <image ...> or <use ...> tag; it brightens from dim at t0."""
    A = Anim(loop)
    over = []
    for step in plan:
        kind, key, t0 = step[:3]
        if kind == 'edge':
            m = re.search(r'<path d="(%s[^"]*)"' % re.escape(key), svg)
            if not m:
                raise SystemExit('motion: edge %r not found' % key)
            d = m.group(1)
            over.append('<path d="%s" pathLength="100" class="lit %s"/>' % (d, A.draw(t0, step[3])))
            over.append(A.dot(d, t0, step[3]))
            continue
        hits = list(re.finditer(key, svg))
        if len(hits) != 1:
            raise SystemExit('motion: %s %r matched %d times' % (kind, key, len(hits)))
        tag = hits[0]
        if kind == 'node':
            stroke = re.search(r'stroke="([^"]+)"', tag.group(0)).group(1)
            cls = A.light(t0, {'stroke': stroke}, {'stroke': CREAM})
        elif kind == 'image':
            # A dark veil over the thumbnail fades out (opacity on <image> itself did not
            # repaint reliably in Chrome's headless render, a veil rect does).
            s = tag.group(0)
            g = re.search(r'translate\(([\d.]+),([\d.]+)\) scale\(([\d.]+)\)', s)
            if g:
                x, y, w = [float(v) for v in g.groups()]
                h = w
            else:
                x, y, w, h = [float(re.search(r'\b%s="([\d.]+)"' % a, s).group(1))
                              for a in ('x', 'y', 'width', 'height')]
            veil = A.light(t0, {'opacity': '0.7'}, {'opacity': '0'})
            new = s + '<rect x="%s" y="%s" width="%s" height="%s" fill="%s" class="%s"/>' % (
                f(x), f(y), f(w), f(h), NODE_FILL, veil)
            svg = svg[:tag.start()] + new + svg[tag.end():]
            continue
        else:
            raise SystemExit('motion: unknown kind %s' % kind)
        s = tag.group(0)
        new = s.replace(' ', ' class="%s" ' % cls, 1)
        svg = svg[:tag.start()] + new + svg[tag.end():]
    style = '<style>\n.lit{fill:none;stroke:%s;stroke-width:2.2;stroke-dasharray:100 101;stroke-dashoffset:100}\n%s\n</style>' % (CREAM, A.style())
    svg = re.sub(r'(<svg[^>]*>)', r'\1\n' + style.replace('\\', r'\\'), svg, count=1)
    return svg.replace('</svg>', '\n'.join(over) + '\n</svg>')


def ascii_check(svg, name):
    try:
        svg.encode('ascii')
    except UnicodeEncodeError as e:
        raise SystemExit('%s: non-ASCII character: %s' % (name, e))
    return svg


# ---------------------------------------------------------------- CIAI
def jpeg_b64(im, w, h):
    buf = io.BytesIO()
    im.resize((w * 2, h * 2)).save(buf, 'JPEG', quality=78, optimize=True)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def ciai(repo):
    from PIL import Image
    root = os.path.join(repo, 'documents', 'thesis', 'images', 'readme')
    src = Image.open(os.path.join(root, 'ciai-mechanism.jpg')).convert('RGB')
    if src.size != (1600, 580):
        raise SystemExit('ciai-mechanism.jpg changed size (%s); re-measure the crops' % (src.size,))
    # inner photo areas of the 2 x 3 grid in ciai-mechanism.jpg (measured from its frames)
    crops = {(r, c): src.crop((x, y, x + 300, y + 200))
             for r, y in enumerate((50, 320)) for c, x in enumerate((30, 660, 1030))}

    W, H, L = 900, 560, 8.0
    A = Anim(L)
    body, top = [], []
    TW, TH = 180, 120
    PX, MX, AX, SX = 30, 250, 470, 690
    MW = 180
    R1, R2 = 170, 350   # thumbnail rows

    def edge(d, t0, t1):
        body.append('<path d="%s" class="edge" marker-end="url(#arr)"/>' % d)
        body.append('<path d="%s" pathLength="100" class="lit %s"/>' % (d, A.draw(t0, t1)))
        top.append(A.dot(d, t0, t1))

    def photo(key, x, y, t_on, label, label_y, cls='b16', role='neutral'):
        body.append('<image x="%d" y="%d" width="%d" height="%d" preserveAspectRatio="none" '
                    'href="data:image/jpeg;base64,%s"/>' % (x, y, TW, TH, jpeg_b64(crops[key], TW, TH)))
        body.append('<rect x="%d" y="%d" width="%d" height="%d" fill="%s" class="%s"/>' % (
            x, y, TW, TH, NODE_FILL, A.light(t_on, {'opacity': '0.7'}, {'opacity': '0'})))
        body.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke-width="1.5" class="%s"/>'
                    % (x, y, TW, TH, A.light(t_on, {'stroke': IDLE_STROKE}, {'stroke': ROLE_ON[role]['stroke']})))
        body.append(text(x + TW / 2, label_y, label, cls, 'middle'))

    def box(x, y, w, h, t_on, rx=10, dashed=False, role='neutral'):
        body.append('<rect x="%s" y="%s" width="%s" height="%s" rx="%s" class="box%s %s"/>'
                    % (f(x), f(y), f(w), f(h), rx, ' dash' if dashed else '', A.light(t_on, NODE_IDLE, ROLE_ON[role])))

    # ---- two training stages
    body.append(text(30, 44, 'CIAI in training', 'b16'))
    box(30, 62, 380, 52, 0.3)
    body.append(text(46, 84, 'Stage A', 'b16'))
    body.append(text(46, 104, 'supervised on Hypersim and InteriorVerse', 'm13'))
    edge('M412 88 H466', 0.5, 0.9)
    box(470, 62, 400, 52, 0.9, role='peach')
    body.append(text(486, 84, 'Stage B (CIAI)', 'b16'))
    body.append(text(486, 104, 'pairs from MID: one scene, two flash directions', 'm13'))

    # ---- the pair goes through one shared model
    photo((0, 0), PX, R1, 1.1, 'Photo, flash A', R1 - 10)
    photo((1, 0), PX, R2, 1.1, 'Photo, flash B', R2 + TH + 22)
    my, mh = R1 + 10, R2 + TH - 10 - (R1 + 10)
    edge('M%d %d H%d' % (PX + TW + 2, R1 + TH / 2, MX - 4), 1.3, 1.7)
    edge('M%d %d H%d' % (PX + TW + 2, R2 + TH / 2, MX - 4), 1.3, 1.7)
    box(MX, my, MW, mh, 1.7, rx=12)
    cx = MX + MW / 2
    body.append(text(cx, my + 34, 'Shared model', 'b16', 'middle'))
    body.append(text(cx, my + 58, 'same weights,', 'm13', 'middle'))
    body.append(text(cx, my + 76, 'two passes', 'm13', 'middle'))
    for i, s in enumerate(['frozen DINOv2-L', 'encoder', 'DPT decoder', 'albedo head', 'shading head']):
        body.append(text(cx, my + 118 + i * 20, s, 'n16', 'middle'))
    body.append(text(cx, my + mh - 16, '18.5M trained params', 'm13', 'middle'))

    # ---- outputs: albedo and shading for each photo
    edge('M%d %d H%d' % (MX + MW + 2, R1 + TH / 2, AX - 4), 1.9, 2.3)
    edge('M%d %d H%d' % (MX + MW + 2, R2 + TH / 2, AX - 4), 1.9, 2.3)
    photo((0, 1), AX, R1, 2.3, 'Albedo A1', R1 - 10, role='mint')
    photo((1, 1), AX, R2, 2.3, 'Albedo A2', R2 + TH + 22, role='mint')
    photo((0, 2), SX, R1, 2.5, 'Shading S1', R1 - 10, role='mint')
    photo((1, 2), SX, R2, 2.5, 'Shading S2', R2 + TH + 22, role='mint')

    # ---- the two losses tie the pair (vertical links between the rows)
    def tie(x, t0, name, line):
        d = 'M%d %d V%d' % (x, R1 + TH + 6, R2 - 6)
        body.append('<path d="%s" class="edge"/>' % d)
        # Loss links stay dashed (dashed = loss in this style), so they fade in lavender
        # instead of using the draw trick, which would overwrite the dash pattern.
        body[-1] = body[-1].replace('class="edge"', 'class="edge dash"')
        body.append('<path d="%s" fill="none" stroke="#D9CBEF" stroke-width="2.2" stroke-dasharray="6 5" '
                    'class="%s"/>' % (d, A.light(t0, {'opacity': '0'}, {'opacity': '1'})))
        cl = A.light(t0 + 0.45, {'opacity': '0.45'}, {'opacity': '1'})
        body.append('<g class="%s">%s%s</g>' % (cl, text(x + 10, R1 + TH + 26, name, 'b16'),
                                                 text(x + 10, R1 + TH + 46, line, 'm13')))
    tie(AX + 8, 2.9, 'L_inv', 'the two albedos agree')
    tie(SX + 8, 3.6, 'L_expl (luminance)', 'shading ratio = image ratio')

    cl = A.light(4.4, {'opacity': '0.35'}, {'opacity': '1'})
    body.append('<g class="%s">%s</g>' % (cl, text(30, H - 22, 'Pairs are used only in training. '
                                                    'At test time the model takes one image, in one pass.', 'n16')))
    if 4.4 > A.hold_end()[0] - 1.0:
        raise SystemExit('CIAI timeline does not fit the loop hold')
    desc = ('Stage A trains with supervision on Hypersim and InteriorVerse. Stage B (CIAI) uses pairs from MID: '
            'two photos of one scene with different flash directions go through one shared model (frozen '
            'DINOv2-L encoder, DPT decoder, albedo and shading heads). L_inv makes the two albedos agree and '
            'L_expl makes the shading ratio match the image ratio. At test time the model takes one image.')
    svg = svg_doc(W, H, 'CIAI training with photo pairs', desc, A, body + top)
    write(os.path.join(root, 'ciai-mechanism-anim.svg'), svg)


if __name__ == '__main__':
    ciai(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

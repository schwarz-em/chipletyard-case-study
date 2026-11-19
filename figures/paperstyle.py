"""House style for ACM sigconf figures (see SKILL.md). Usage:
    import paperstyle as ps; ps.setup()   # from figures/; the paper's fonts are optional, see setup()
    fig, ax = plt.subplots(figsize=(ps.COL/72, 120/72)); ps.value_axis(ax, 'y'); ...
    ps.save(fig, 'Figures/name.pdf')
"""
import glob, os
import matplotlib as mpl
from matplotlib import font_manager

COL, TEXT = 241.0, 506.0                       # pt
BLUE, VERM, GREEN, PURPLE = '#0072B2', '#D55E00', '#009E73', '#CC79A7'
SKY, ORANGE, YELLOW = '#56B4E9', '#E69F00', '#F0E442'
LIGHTBLUE, REFGREY, GRIDGREY = '#9CC5E3', '#9E9E9E', '#D9D9D9'
CYCLE = [BLUE, VERM, GREEN, PURPLE, SKY, ORANGE, YELLOW]
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']
FONT_CACHE = os.path.expanduser('~/.cache/acm-paper-fonts')
FACES = {'R': 'LinBiolinum_R.otf', 'RB': 'LinBiolinum_RB.otf', 'RI': 'LinBiolinum_RI.otf'}


def otf_to_ttf(source, target):
    """Redraw CFF (cubic) outlines as TrueType (quadratic) ones, within 1 font unit."""
    from fontTools.ttLib import TTFont, newTable
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    font = TTFont(source)
    glyphs, order = font.getGlyphSet(), font.getGlyphOrder()
    glyf = newTable('glyf'); glyf.glyphOrder = order; glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf[name] = pen.glyph()
    font['glyf'], font['loca'] = glyf, newTable('loca')
    maxp = font['maxp']; maxp.tableVersion = 0x00010000
    for f in ('maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs',
              'maxStackElements', 'maxSizeOfInstructions', 'maxComponentElements'):
        setattr(maxp, f, 0)
    maxp.maxZones = 1
    font['head'].indexToLocFormat = 0; font['head'].glyphDataFormat = 0
    font['post'].formatType = 2.0; font['post'].extraNames = []; font['post'].mapping = {}
    del font['CFF ']
    if 'VORG' in font: del font['VORG']
    font.sfntVersion = '\x00\x01\x00\x00'
    font.save(target)


def fonts():
    """Convert Biolinum OTFs (from the Tectonic cache) to TTF once; register them."""
    os.makedirs(FONT_CACHE, exist_ok=True)
    for face, otf in FACES.items():
        ttf = os.path.join(FONT_CACHE, otf.replace('.otf', '.ttf'))
        if not os.path.exists(ttf):
            src = glob.glob(os.path.expanduser(f'~/.cache/tectonic/bundles/data/*/{otf}'))
            if not src:
                raise FileNotFoundError(f'{otf}: build the paper with tectonic once to fetch it')
            otf_to_ttf(src[0], ttf)
        font_manager.fontManager.addfont(ttf)
    return font_manager.FontProperties(fname=os.path.join(FONT_CACHE, 'LinBiolinum_R.ttf')).get_name()


def setup():
    try:
        family = fonts()
    except FileNotFoundError as e:   # Linux Biolinum comes from a Tectonic build of the paper; fall back if absent
        import warnings
        warnings.warn(f"{e}; using matplotlib's default font (layout matches, typeface differs)")
        family = mpl.rcParams['font.family']
    mpl.rcParams.update({
        'font.family': family, 'font.size': 6.5, 'axes.labelsize': 7,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'axes.linewidth': 0.5, 'lines.linewidth': 0.8,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.visible': False, 'ytick.minor.visible': False,
        'axes.prop_cycle': mpl.cycler(color=CYCLE),
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.axisbelow': True, 'axes.grid': False,
        'legend.frameon': True, 'legend.facecolor': 'white', 'legend.edgecolor': 'none',
        'legend.framealpha': 1,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'savefig.pad_inches': 0.02,
        'figure.constrained_layout.use': True,
        'figure.constrained_layout.w_pad': 0.02, 'figure.constrained_layout.h_pad': 0.02,
    })
    return family


def value_axis(ax, which='y'):
    """Grid on the value axis only; category axis without line or ticks."""
    ax.grid(True, axis=which, color=GRIDGREY, linewidth=0.4)
    cat = 'x' if which == 'y' else 'y'
    ax.spines['bottom' if cat == 'x' else 'left'].set_visible(False)
    ax.tick_params(axis=cat, length=0)


def svg_postscript_fonts(svg_path):
    """Name the exact Biolinum faces by PostScript name in an SVG, so Illustrator can't resolve the family to
    another face (e.g. 'Linux Biolinum Keyboard O', which draws every letter as a capital keycap)."""
    import re
    s = open(svg_path).read()

    def fix(m):
        st = m.group(1)
        bold = re.search(r"font-weight:\s*(700|bold)", st) is not None
        italic = re.search(r"font-style:\s*italic", st) is not None
        face = "LinBiolinumO" + ("B" if bold else "") + ("I" if italic and not bold else "") + ("O" if italic and bold else "")
        st = re.sub(r"font-family:\s*'Linux Biolinum O'", f"font-family: '{face}'", st)
        st = re.sub(r"font-weight:\s*(700|bold);\s*", "", st)
        st = re.sub(r"font-style:\s*italic;\s*", "", st)
        return f'style="{st}"'
    s = re.sub(r'style="([^"]*Linux Biolinum O[^"]*)"', fix, s)
    open(svg_path, "w").write(s)


def save(fig, path, svg=True):
    """Vector PDF (pad 0.02) and, for Illustrator, an SVG with live text."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    # No bbox_inches='tight': it would change the page width away from COL/TEXT.
    # Use fig = plt.figure(figsize=..., layout='constrained') with
    # fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02) to keep a 0.02 in pad.
    fig.savefig(path)
    if svg:
        fig.savefig(os.path.splitext(path)[0] + '.svg')
        svg_postscript_fonts(os.path.splitext(path)[0] + '.svg')

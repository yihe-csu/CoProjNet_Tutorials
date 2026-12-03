"""Fixed-frame figure export, editable labels and alignment QA."""
from pathlib import Path
import io,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image,display
from PIL import Image as PILImage
from ._shared import file_sha256 as sha256
from .manuscript_figures._alignment import require_matplotlib_panel_alignment

def _visible_text(fig):
    hidden=set()
    for ax in fig.axes:
        for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            lo,hi=sorted(limits)
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not lo<=tick.get_loc()<=hi:hidden.update([id(tick.label1),id(tick.label2)])
    return [t for t in fig.findobj(matplotlib.text.Text)
            if t.get_visible() and t.get_text().strip() and id(t) not in hidden]


def export(fig, output_dir, name, groups=None):
    """Keep the declared physical frame; record measured geometry, render and preview."""
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    options={}
    if isinstance(groups,dict):options.update(groups)
    elif groups is not None:
        ids={ax:f'axes{i}' for i,ax in enumerate(fig.axes)}
        options['panel_ids']=ids
        options['row_groups']=[[ids.get(ax,ax) for ax in row] for row in groups]
    alignment=require_matplotlib_panel_alignment(fig,json_out=out/f'{name}.alignment.json',
                                                 tolerance_pt=1.5,gutter_tolerance_pt=1.5,**options)
    width,height=fig.canvas.get_width_height();renderer=fig.canvas.get_renderer()
    outside=[]
    for t in _visible_text(fig):
        box=t.get_window_extent(renderer)
        # Clipped annotations deliberately inside the plot do not expand canvas.
        if t.get_clip_on():continue
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width+1 or box.y1 > height+1:
            outside.append(t.get_text())
    if outside:raise ValueError(f'{name}: text outside fixed canvas: {outside}')
    files={}
    with matplotlib.rc_context({'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':None}):
        for suffix in ('png','pdf','svg'):
            path=out/f'{name}.{suffix}'
            fig.savefig(path,dpi=600,bbox_inches=None,facecolor=fig.get_facecolor())
            files[suffix]=dict(bytes=path.stat().st_size,sha256=sha256(path))
    glyphs=[t.get_fontsize() for t in _visible_text(fig)]
    report=dict(width_mm=float(fig.get_figwidth()*25.4),height_mm=float(fig.get_figheight()*25.4),
                png_dpi=600,fixed_canvas=True,text_outside_canvas=outside,
                editable_text=True,minimum_matplotlib_font_pt=min(glyphs) if glyphs else None,
                three_dimensional_content='Rasterized original renderer where present; labels and statistical marks retain vectors',
                alignment_verdict=alignment.get('verdict'),files=files)
    (out/f'{name}.qa.json').write_text(json.dumps(report,indent=2))
    # Notebook thumbnails are actual newly exported images, not historical figures.
    with PILImage.open(out/f'{name}.png') as im:
        im.thumbnail((1250,1100));buf=io.BytesIO();im.save(buf,format='PNG')
    display(Image(data=buf.getvalue()))
    plt.close(fig)
    return out/f'{name}.png'


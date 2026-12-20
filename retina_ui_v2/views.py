"""English presentation of one input and its own outputs."""
from html import escape
import math
from uuid import uuid4
from _baseline import prototype_core_v1 as core

HEADER = """<header class="ri-head"><div class="ri-head-inner"><div class="ri-brand"><b aria-hidden="true">ri</b><span>Retina Insight<small>EXPLAINABLE DR</small></span></div><button type="button" class="ri-quiet" data-about>About this model</button></div></header>
<dialog id="ri-about" aria-labelledby="ri-about-title"><div class="ri-dialog"><p class="ri-kicker">ABOUT</p><h2 id="ri-about-title">About this model</h2><p>Retina Insight grades a colour retinal (fundus) photograph on the five-level diabetic retinopathy scale, from 0 (no apparent retinopathy) to 4 (proliferative retinopathy). The model, called A3 in this project, was trained on the APTOS 2019 photographs and does not change while you use the app. It combines a DenseNet121 image network, image regions that follow visible edges, a graph attention network that links neighbouring regions, and a vision transformer.</p><p>The two maps show how the model reached its result. Regional relevance shows the areas it drew on most. Region relationships shows pairs of neighbouring areas that pushed its score up or down. Neither map marks confirmed lesions, and the camera, framing and image quality can all change the result.</p><p>Retina Insight is for research and teaching. It does not give a diagnosis and should not be used for clinical decisions.</p><p>Use one original colour fundus photograph. Images that look too different from the training photographs are not graded. A picture made of several fundus photographs, such as a collage, may still be graded. The app cannot tell whether a photograph is good enough for clinical grading. Clear removes the image and the result from the page. The temporary copy of an upload is deleted automatically within about 15 minutes, or when the app is closed.</p><button type="button" class="ri-quiet" data-close-about>Close</button></div></dialog>"""
HEADER += """<dialog id="ri-zoom" aria-label="Larger view"><div class="ri-zoom-box"><div class="ri-zoom-body"></div><button type="button" class="ri-quiet" data-close-zoom>Close</button></div></dialog>"""
HEADER += """<div id="ri-busy" popover="manual" hidden role="status" aria-live="polite" aria-atomic="true"><div class="ri-busy-centre"><span class="ri-spinner" aria-hidden="true"></span><span class="ri-busy-label"></span></div></div>"""
FOOTER = '<footer class="ri-foot"><div><span>For research and teaching only. Not a medical diagnosis.</span><span>CP2 · Retina Insight</span></div></footer>'
INTRO = '<div class="ri-intro"><p class="ri-kicker">ANALYSIS WORKSPACE</p><h1>See how the model grades a retinal photograph.</h1><p>Upload a colour fundus photograph to see the diabetic retinopathy (DR) grade the model gives it, the areas it relied on, and how neighbouring areas affected the result. This is a research tool and does not give a medical diagnosis.</p></div>'
INPUT_TITLE = '<div><p class="ri-kicker">01 / INPUT IMAGE</p><h2>Retinal photograph</h2></div>'
SAMPLE_NOTE = '<p class="ri-fine">Try the app with a sample photograph. The APTOS sample comes from the training set, so its result says nothing about how well the model works on new images. Samples are analysed in the same way as uploads.</p>'
INPUT_NOTE = '<p class="ri-fine">One original colour fundus photograph, upright, as a JPEG or PNG (up to 20 MB and 25 megapixels).</p>'
# International Clinical Diabetic Retinopathy severity scale, international definitions
# (Wilkinson et al., 2003, Ophthalmology 110(9), 1677-1682), in plain words.
GRADE_MEANING = (
    "No signs of diabetic retinopathy.",
    "Only microaneurysms, which are tiny bulges in the walls of small blood vessels.",
    "More than microaneurysms alone, but fewer changes than the severe stage.",
    "At least one of three signs of severe damage is present. These are more than 20 bleeds in each quarter of the retina, "
    "clearly beaded veins in two or more quarters, or prominent abnormal small vessels in one or more quarters. No new vessels have grown yet.",
    "New, fragile blood vessels have started to grow, or there is bleeding into the gel of the eye or in front of the retina.",
)
STEPS = (("Grade", "The predicted DR grade and how the model divided its output across the five grades."), ("Regional relevance", "The areas of the photograph the model drew on most."), ("Region relationships", "Pairs of neighbouring areas that pushed the score for the grade up or down."))


def intro_panel(title="Start with a retinal photograph.", message="Choose a photograph, then select Analyse image.", mode="empty"):
    cards = ''.join(f'<article class="ri-step"><span>0{i}</span><h3>{name}</h3><p>{desc}</p></article>' for i,(name,desc) in enumerate(STEPS,1))
    receipt = f' data-receipt="{uuid4().hex}"' if mode in ("ready","error","failed","cleared") else ""
    return (f'<section class="ri-panel" data-stage="{mode}"{receipt} aria-live="polite"><p class="ri-kicker">02 / WORKSPACE</p><h2>{escape(title)}</h2>'
            f'<p class="ri-description">{escape(message)}</p><div class="ri-grid3">{cards}</div></section>')


def photo(image, alt):
    return core.image_html(image, alt)


def figure(image, alt, caption):
    return f'<figure>{photo(image,alt)}<figcaption>{escape(caption)}</figcaption></figure>'


def input_view(selection):
    if selection is None:
        return '<div class="ri-drop"><span aria-hidden="true">↑</span><strong>Choose one fundus image</strong><p>JPEG or PNG</p></div>'
    item = selection.prepared
    return (photo(item.preview, 'Original fundus photograph') +
            f'<p class="ri-name">{escape(selection.name)}</p><p class="ri-fine">{escape(selection.source)} · {int(item.original_size[0])} × {int(item.original_size[1])} px</p>')


def pairs_html(items, sign, key=None):
    if items is None:
        return '<p class="ri-fine">The list of links is not available for this result.</p>'
    if not items:
        return '<p class="ri-fine">'+('No link raised the score for this photograph.' if sign>0 else 'No link lowered the score for this photograph.')+'</p>'
    rows=[]
    for rank,item in enumerate(items[:5],1):
        a,b=map(int,item["regions"]); val=float(item["signed_score"])
        if not math.isfinite(val) or sign*val<=0:
            raise ValueError("Unexpected signed relationship record.")
        link=f' data-link="{key}-{rank}" tabindex="0"' if key else ''
        rows.append(f'<tr{link}><td>{rank}</td><td>{a} ↔ {b}</td><td>{val:+.4f}</td></tr>')
    return '<table class="ri-pairs"><thead><tr><th>Rank</th><th>Regions</th><th>Effect on score</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'


def stack(base, over, alt):
    """The photograph with the map on top; the map's opacity follows the Map strength control."""
    return f'<div class="ri-stack">{photo(base, "")}{photo(over, alt)}</div>'


def link_marks(points, key):
    """Hidden highlight for each ranked link, drawn over the 384 x 384 grid of the relationship image."""
    groups = []
    for rank, ((x1, y1), (x2, y2)) in enumerate(points, 1):
        groups.append(f'<g data-mark="{key}-{rank}"><line class="ri-mark-halo" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
                      f'<line class="ri-mark-line" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
                      f'<circle class="ri-mark-dot" cx="{x1}" cy="{y1}" r="7"/><circle class="ri-mark-dot" cx="{x2}" cy="{y2}" r="7"/></g>')
    return '<svg class="ri-linkmarks" viewBox="-0.5 -0.5 384 384" aria-hidden="true">' + ''.join(groups) + '</svg>'


ZOOM = '<button type="button" class="ri-quiet ri-zoom" data-zoom>View larger</button>'


def results(selection, result, record, field, reason, mask=None):
    grade=int(result['prediction']); probs=list(map(float,result['probabilities']))
    if len(probs)!=5 or grade not in range(5) or any(not math.isfinite(v) or not 0<=v<=1 for v in probs) or abs(sum(probs)-1)>1e-5 or probs.index(max(probs))!=grade:
        raise ValueError("Invalid five-class prediction.")
    short_names=('No apparent DR','Mild NPDR','Moderate NPDR','Severe NPDR','Proliferative DR')
    bars=[]
    for i,(name,v) in enumerate(zip(core.CLASSES,probs)):
        bars.append(f'<li class="ri-prob"><div><span><span class="ri-long">{i} · {escape(name)}</span><span class="ri-short" title="{escape(name)}">{i} · {short_names[i]}</span></span><b class="ri-unit">{100*v:.2f}%</b></div><div class="ri-track"><i style="width:{100*v:.6f}%"></i></div></li>')
    tabs=('Grade','Regional relevance','Region relationships'); keys=('overview','relevance','relations')
    compact=('Grade','Relevance','Relationships')
    nav=''.join(f'<button type="button" role="tab" id="rt-{k}" aria-label="{s}" aria-selected="{str(n==0).lower()}" aria-controls="rp-{k}" tabindex="{0 if n==0 else -1}" data-tab="{k}"><span class="ri-tab-full" aria-hidden="true">{s}</span><span class="ri-tab-compact" aria-hidden="true">{short}</span></button>' for n,(k,s,short) in enumerate(zip(keys,tabs,compact)))
    def panel(k,html,first=False):
        return f'<section role="tabpanel" id="rp-{k}" aria-labelledby="rt-{k}"{"" if first else " hidden"}>{html}</section>'
    data=result['metrics']
    overview=(f'<p class="ri-kicker">PREDICTION</p><h2>Predicted grade</h2><div class="ri-two"><article class="ri-stat"><p>Predicted DR grade</p><strong class="ri-grade">Grade {grade}</strong><h3><span class="ri-choice-long">{escape(core.CLASSES[grade])}</span><span class="ri-choice-short" title="{escape(core.CLASSES[grade])}">{short_names[grade]}</span></h3><div class="ri-meaning"><h4>What this grade means</h4><p>{escape(GRADE_MEANING[grade])}</p><p class="ri-fine">Based on the International Clinical Diabetic Retinopathy scale (Wilkinson et al., 2003). The model gives the grade from the whole photograph and does not check for these signs one by one.</p></div></article><article class="ri-probcard"><h3>Model output for each grade</h3><ul class="ri-bars">{"".join(bars)}</ul><p class="ri-abbr">NPDR = non-proliferative diabetic retinopathy.</p></article></div>'
              '<p class="ri-callout">The percentages show how the model divided its output across the five grades for this photograph. They do not tell you how likely the grade is to be correct, and the grade is not a diagnosis.</p>')
    disabled=' disabled aria-describedby="ri-field-note"' if field is None else ''
    if field is not None and mask is not None:
        base_field = selection.prepared.rgb.copy(); base_field[~mask] = 0
        fieldimage = '<div data-map="field" data-zoomable hidden>'+stack(base_field, field, 'Relevance map with the area outside the retina blacked out')+'</div>'
    elif field is not None:
        fieldimage = '<div data-map="field" data-zoomable hidden>'+photo(field,'Relevance map with the area outside the retina blacked out')+'</div>'
    else:
        fieldimage = ''
    fieldnote=(reason+' The whole-image view is still available.') if field is None else 'Retina only blacks out the area around the round retinal image so the map is easier to read. Only the picture changes. The grade and the map values stay the same.'
    roll=('<p class="ri-kicker">ATTENTION ROLLOUT</p><h2>Regional relevance</h2><p>Brighter areas are the parts of the photograph the model drew on most. The colours compare areas within this photograph only.</p>'
          f'<div class="ri-switch" role="group" aria-label="Relevance display"><button type="button" data-fov="full" aria-pressed="true">Whole image</button><button type="button" data-fov="field" aria-pressed="false"{disabled}>Retina only</button></div>'
          f'<div class="ri-two">{figure(selection.prepared.rgb,"The photograph as the model sees it, 384 by 384 pixels","The photograph as the model sees it (384 × 384 pixels)")}<figure><div data-map="full" data-zoomable>{stack(selection.prepared.rgb, result["overlay"], "Relevance map over the whole image")}</div>{fieldimage}<figcaption class="ri-legend" aria-label="Colour scale from dark purple, drawn on least, to bright yellow, drawn on most"><span>Least</span><i aria-hidden="true"></i><span>Most</span></figcaption>'
          '<div class="ri-strength"><label for="ri-strength-input">Map strength</label><input id="ri-strength-input" type="range" min="0" max="100" step="5" value="100" data-strength aria-describedby="ri-strength-note"><output for="ri-strength-input" data-strength-value>100%</output></div>'
          f'<p class="ri-fine" id="ri-strength-note">Lower the map strength to see more of the photograph under the colours.</p>{ZOOM}</figure></div>'
          f'<p id="ri-field-note" class="ri-callout">{escape(fieldnote)} The map is the same whichever grade is predicted. It shows where the model looked and does not mark lesions.</p>')
    slic=result.get('slic_views')
    outlined=isinstance(slic,dict) and all(slic.get(k) is not None for k in ('positive','negative'))
    availability='' if outlined else ' disabled'
    hint=('The outlines also cover the black border, because the model divides the whole square image into regions.' if outlined else 'Region outlines are not available for this result.')
    drawing_control=(f'<div class="ri-slic-options"><button type="button" class="ri-quiet ri-slic" data-slic aria-pressed="false" aria-controls="ri-sign-positive ri-sign-negative" aria-describedby="ri-slic-note"{availability}>'
                     '<span class="ri-toggle-track" aria-hidden="true"></span>Show region outlines</button>'
                     f'<span class="ri-slic-count">{int(data["regions"])} regions</span></div>'
                     f'<p class="ri-fine" id="ri-slic-note">Each dot is one region, and each number matches a rank in the table. {hint}</p>')
    points=result.get('link_points') or {}
    signs=[]
    for key,title,sgn,desc in [('positive','Links that raise the score',1,f'If more information passed along these orange links, the score for Grade {grade} would go up.'),('negative','Links that lower the score',-1,f'If more information passed along these cyan links, the score for Grade {grade} would go down.')]:
        val=result.get(key); pairs=record.get('top_'+key)
        alt=title+' for Grade '+str(grade)
        marks=points.get(key)
        linked=bool(marks) and pairs is not None and len(marks)==min(len(pairs),5)
        svg=link_marks(marks,key) if linked else ''
        if val is None:
            art='<p>This view is not available for this result.</p>'
        elif outlined:
            art=(f'<figure><div class="ri-linkwrap" data-zoomable><div data-slic-view="off">{photo(val,alt)}</div>'
                 f'<div data-slic-view="on" hidden>{photo(slic[key],alt+", with region outlines")}</div>{svg}</div>'
                 f'<figcaption>{escape(desc)}</figcaption>{ZOOM}</figure>')
        else:
            art=f'<figure><div class="ri-linkwrap" data-zoomable>{photo(val,alt)}{svg}</div><figcaption>{escape(desc)}</figcaption>{ZOOM}</figure>'
        hint='<p class="ri-fine">Point at a row, or select it, to highlight that link on the map.</p>' if linked and pairs else ''
        signs.append(f'<article id="ri-sign-{key}"><h3>{title}</h3>{art}<div class="ri-pairs-box">{pairs_html(pairs,sgn,key if linked else None)}{hint}</div></article>')
    relation=(f'<p class="ri-kicker">GRAPH ATTENTION</p><h2>Region relationships</h2><p>The model links each region with its neighbours. The links below are ranked by how strongly they affect the model’s score for Grade {grade}. Orange links push the score up and cyan links push it down.</p>'
              f'{drawing_control}<div class="ri-two">{"".join(signs)}</div><p class="ri-callout">The five strongest links of each colour are shown. Each link shows how the model’s score responds to it for this photograph. A link is not a blood vessel and does not mark a confirmed lesion.</p>')
    return (f'<div class="ri-results" data-stage="result" data-receipt="{uuid4().hex}"><nav class="ri-tabs" role="tablist" aria-label="Analysis results">{nav}</nav><div class="ri-panel">'
            +panel('overview',overview,True)+panel('relevance',roll)+panel('relations',relation)
            +f'</div><p class="ri-fine ri-meta">{int(data["regions"])} regions · analysed in {float(data["backend_compute_seconds"]):.1f} s</p></div>')


def status(title, detail="", kind="normal"):
    return f'<div class="ri-status {kind}" role="status"><strong>{escape(title)}</strong>{("<p>"+escape(detail)+"</p>") if detail else ""}</div>'

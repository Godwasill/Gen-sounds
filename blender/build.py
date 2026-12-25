"""blender -b -t 8 --factory-startup --python-exit-code 1 -P blender/build.py"""
import bpy, base64, json, math, re, sys
from pathlib import Path
from mathutils import Vector
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
meta=json.loads(re.search('const HEAD_META=(.*?);',(ROOT/'index.html').read_text())[1])
b=base64.b64decode(''.join(p.read_text().split('"')[1] for p in sorted((ROOT/'assets/head').glob('model-*.js'))))
n=meta['nv']; t=meta['nt']
f=np.frombuffer(b,'<u4',t*3).reshape(-1,3)
v=np.frombuffer(b,'<u2',n*3,12*t).reshape(-1,3)/65535*(np.subtract(meta['bmax'],meta['bmin']))+meta['bmin']
nor=np.frombuffer(b,'i1',n*3,12*t+n*6).reshape(-1,3)/127
x,y,z=v.T
# Find the two disconnected eyes by connectivity, not by a spatial cut.
def expand(mask,steps):
    for _ in range(steps):
        old=mask.sum()
        mask[f[mask[f].any(1)]]=True
        if old==mask.sum(): break
    return mask
eyes=expand(np.arange(n)==0,120)|expand(np.arange(n)==770,120)
assert eyes.sum()==6276
a=abs(x)
def smooth(lo,hi,q):
    u=np.clip((q-lo)/(hi-lo),0,1)
    return u*u*(3-2*u)
def bell(q): return np.exp(-q*q)
def blur(q,steps):
    # Heat diffusion stays on the surface across folded and overlapping lips.
    i,j=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])).T
    deg=np.maximum(1,np.bincount(i,minlength=n))
    for _ in range(steps):
        q=.4*q+.6*np.bincount(i,weights=q[j],minlength=n)/deg
    return q
def axes(p):
    return np.ascontiguousarray(p[:,[0,2,1]]*[1,-1,1],np.float32)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
mesh=bpy.data.meshes.new('techno~ | 102377')
mesh.from_pydata(axes(v).tolist(),[],f.tolist())
mesh.update()
mesh.polygons.foreach_set('use_smooth',np.ones(t,dtype=bool))
head=bpy.data.objects.new('techno~',mesh)
sc.collection.objects.link(head)
head.select_set(True)
bpy.context.view_layer.objects.active=head
head.shape_key_add(name='Basis')
def key(name,dx,dy,dz):
    k=head.shape_key_add(name=name,from_mix=False)
    delta=np.stack(np.broadcast_arrays(dx,dy,dz),axis=1)
    delta[np.max(abs(delta),axis=1)<.00004]=0
    k.data.foreach_set('co',axes(v+delta).ravel())

# Separate lip contact by the direction of the surface, then diffuse the mask.
seam=-.683-.024*(a/.245)**2
lower=blur(np.where(abs(y-seam)<.009,nor[:,1]>0,y<seam).astype(float),19)
lip=bell((y-seam)/.14)*smooth(.33,.15,a)*smooth(.52,.74,z)
jaw=smooth(.04,.77,z)*smooth(1.62,1.08,-y)*smooth(.77,.36,a)
# Taper the opening to zero at the corners, keeping the lower jaw mobile.
taper=1-.74*smooth(.085,.264,a)*smooth(-.97,-.71,y)
weight=jaw*(lower*taper*smooth(.38,.25,a)+smooth(-.55,-.99,y)*smooth(.25,.38,a))
key('Jaw',-.016*x*weight,-.113*weight+.014*(1-lower)*lip*taper-.018*lip*(1-taper),
    -.038*weight*smooth(-.60,-1.16,y)+.008*lip)
pout=bell((y+.697)/.151)*bell(a/.297)*smooth(.60,.83,z)
key('Round',-.41*x*pout,.06*(y+.69)*pout,.074*pout)
smile=bell((a-.258)/.166)*bell((y+.69)/.167)*smooth(.45,.73,z)
key('Corners',.037*np.sign(x)*smile,.060*smile,-.018*smile)
for side,name in [(1,'Brow.L'),(-1,'Brow.R')]:
    w=bell((x*side-.302)/.23)*bell((y-.207)/.138)*smooth(.43,.67,z)*smooth(.025,.15,y)*(~eyes)
    key(name,.012*side*w,.092*w,.021*w)
# The upper lid rolls down over the cornea, lower lid lifts slightly.
u=(a-.333)/.166
mid=.003+.013*u-.013*u*u+.005*(x<0)
upper=blur(smooth(-.014,.014,y-mid),10)
arc=np.interp(a,[.14,.18,.205,.24,.28,.32,.36,.40,.44,.465,.495,.53],
                [0,.14,.36,.65,.89,1,1,.9,.64,.36,.06,0])
w=blur(arc*smooth(.548,.69,z)*smooth(.204,.052,abs(y-mid))*(~eyes),5)
key('Blink',0,w*(.022-.126*upper),w*(.020-.012*upper)-eyes.astype(float)*.014)
# Materials
def metal(name,color,rough):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    bs=mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Metallic'].default_value=1
    bs.inputs['Roughness'].default_value=rough
    mat.diffuse_color=(*color,1);mat.metallic=1;mat.roughness=rough
    mesh.materials.append(mat)
metal('Rhodium',(.79,.83,.89),.064)
metal('Black chrome',(.084,.094,.116),.051)
metal('Recess',(.011,.012,.015),.46)
recess=(z<.82-1.65*x*x)&(a<.258)&(abs(y+.69)<.129)
mesh.polygons.foreach_set('material_index',np.where(eyes[f[:,0]],1,np.where(recess[f].all(1),2,0)).astype('i'))
# Export sparse position and normal deltas from actual Blender keys, in WebGL axes.
def export():
    raw=[]; keys=mesh.shape_keys.key_blocks
    def xyz(arr):
        p=np.array(arr,dtype=np.float32).reshape(n,3)
        return p[:,[0,2,1]]*[1,1,-1]
    def coords(k):
        out=np.empty(n*3,'f');k.data.foreach_get('co',out);return xyz(out)
    base=coords(keys[0]); normals=xyz(keys[0].normals_vertex_get())
    for k in list(keys)[1:]:
        dp=coords(k)-base
        dn=xyz(k.normals_vertex_get())-normals
        ids=np.where((abs(dp).max(1)>.00004)|(abs(dn).max(1)>.004))[0]
        pack=np.column_stack([ids&65535,ids>>16,np.round(dp[ids]*160000),np.round(dn[ids]*15500)]).astype('<i2')
        raw.append([k.name,base64.b64encode(pack.tobytes()).decode()])
        print(k.name,len(ids),abs(dp).max(),abs(dn).max())
    (ROOT/'assets/head/expressions.js').write_text('window.technoShapes='+json.dumps(raw,indent=1)+';\n')
export()
def point(o,loc,target=(0,0,-.15)):
    o.location=loc
    o.rotation_euler=(Vector(target)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
# Soft sources in the reflection environment. Each lobe has its own editable axis and falloff.
sc.world=bpy.data.worlds.new('Studio');sc.world.use_nodes=True
sc.world.cycles.sampling_method='NONE'
tree=sc.world.node_tree
tree.nodes.clear()
def node(kind,label,X,Y):
    q=tree.nodes.new(kind);q.location=(X,Y);q.label=label;return q
def link(src,dst,i):
    tree.links.new(src,dst.inputs[i])
coord=node('ShaderNodeTexCoord','Studio',-1400,0)
last=None
def source(label,direction,width,energy,tint):
    global last
    row=-source.count*220;source.count+=1
    axis=node('ShaderNodeVectorMath',label,-1080,row);axis.operation='DOT_PRODUCT'
    axis.inputs[1].default_value=Vector(direction).normalized()
    # World Generated points back to the camera.
    link(coord.outputs['Generated'],axis,0)
    pos=node('ShaderNodeMath','Positive',-860,row);pos.operation='MAXIMUM';pos.inputs[1].default_value=0
    link(axis.outputs[1],pos,0)
    power=node('ShaderNodeMath','Falloff',-650,row);power.operation='POWER'
    power.inputs[1].default_value=width;link(pos.outputs[0],power,0)
    add=node('ShaderNodeMixRGB',label,-425+source.count*170,row);add.blend_type='ADD'
    link(power.outputs[0],add,0)
    if last:link(last,add,1)
    else:add.inputs[1].default_value=(.006,.008,.011,1)
    add.inputs[2].default_value=(*[x*energy for x in tint],1)
    last=add.outputs[0]
source.count=0
cold=(.79,.889,1);warm=(1,.926,.81);white=(1,1,1)
source('Skylight',(.3,-.4,1),3,.38,cold)
source('Overhead',(-.42,-.49,.91),15,4.7,white)
source('Left',(-1,-.32,.02),26,5.6,cold)
source('Rim',(.9,.48,.23),19,7,white)
source('Front',(.47,-1,.14),32,1.55,warm)
source('Floor',(-.28,-.32,-1),14,1.6,cold)
source('Behind',(0,1,-.17),6,2.4,cold)
source('Hairline',(-.38,-1,-.16),230,2.9,white)
source('Bounce',(1,-.3,-.49),65,3.2,white)
# Narrow strip reflection with a soft edge.
def strip(direction,up,strength,row):
    global last
    d=Vector(direction).normalized(); axis=Vector(up).cross(d).normalized()
    def dot(label,v,y):
        q=node('ShaderNodeVectorMath',label,-1000,y);q.operation='DOT_PRODUCT'
        q.inputs[1].default_value=v;link(coord.outputs['Generated'],q,0)
        return q.outputs[1]
    line=dot('Strip axis',axis,row)
    dist=node('ShaderNodeMath','Distance',-770,row);dist.operation='ABSOLUTE';link(line,dist,0)
    band=node('ShaderNodeMapRange','Edge',-560,row);band.interpolation_type='SMOOTHSTEP'
    band.inputs[1].default_value=.019;band.inputs[2].default_value=.085
    band.inputs[3].default_value=1;band.inputs[4].default_value=0;link(dist.outputs[0],band,0)
    pos=dot('Panel normal',d,row-230)
    fade=node('ShaderNodeMapRange','Length',-560,row-320);fade.interpolation_type='SMOOTHSTEP'
    fade.inputs[1].default_value=.65;fade.inputs[2].default_value=.90;link(pos,fade,0)
    fac=node('ShaderNodeMath','Strip',-300,row);fac.operation='MULTIPLY'
    link(band.outputs[0],fac,0);link(fade.outputs[0],fac,1)
    add=node('ShaderNodeMixRGB','Stripbox',780,row);add.blend_type='ADD'
    link(fac.outputs[0],add,0);link(last,add,1);add.inputs[2].default_value=(strength,strength,strength,1)
    last=add.outputs[0]
strip((-.68,-1,.1),(.13,0,1),2.8,-2150)
strip((.60,-.69,-.39),(.95,0,.25),1.65,-2880)
lightpath=node('ShaderNodeLightPath','Black background',990,-3190)
mix=node('ShaderNodeMixRGB','Camera',1170,-2780)
link(lightpath.outputs['Is Camera Ray'],mix,0);link(last,mix,1)
mix.inputs[2].default_value=(.002,.0024,.0036,1)
bg=node('ShaderNodeBackground','Studio',1370,-2780);link(mix.outputs[0],bg,0)
out=node('ShaderNodeOutputWorld','World',1580,-2780);link(bg.outputs[0],out,0)
cam=bpy.data.objects.new('Portrait',bpy.data.cameras.new('85 mm'))
sc.collection.objects.link(cam);sc.camera=cam;cam.data.lens=85
point(cam,(0,-7.15,-.09),(0,0,-.24))
sc.render.engine='CYCLES';sc.cycles.samples=48;sc.cycles.sample_clamp_indirect=3;sc.cycles.blur_glossy=1.5;sc.cycles.max_bounces=4
sc.cycles.use_denoising=False;sc.cycles.preview_samples=8
sc.render.resolution_x=1080;sc.render.resolution_y=1350;sc.render.resolution_percentage=100
sc.render.fps=24;sc.render.filepath='//frames/techno-'
sc.render.image_settings.file_format='PNG';sc.render.use_sequencer=False
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast'
sc.sync_mode='AUDIO_SYNC'
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        space=area.spaces.active
        space.region_3d.view_perspective='CAMERA'
        space.region_3d.view_camera_zoom=10
        space.overlay.show_overlays=False
        space.shading.type='SOLID';space.shading.light='MATCAP'
        space.shading.studio_light='metal_shiny.exr'
        space.shading.color_type='MATERIAL'
        space.shading.background_type='WORLD'
    if area.type=='PROPERTIES':area.spaces.active.context='DATA'
audio=bpy.data.texts.load(str(HERE/'audio.py'),internal=True)
namespace={'__name__':'audio'}
exec(compile(audio.as_string(),'audio.py','exec'),namespace)
namespace['bake'](HERE/'2026.wav')
bpy.ops.file.pack_all()
assert all(s.packed_file for s in bpy.data.sounds)
bpy.ops.wm.save_as_mainfile(filepath=str(HERE/'techno.blend'),compress=True)

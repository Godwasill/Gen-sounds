"""For a new take, edit WAV below in Blender's Text Editor and press Run Script.
16-bit PCM WAV, mono/stereo. Replaces the generated curves on techno~ and the demo strip."""
import bpy, numpy as np, wave, math
from pathlib import Path
WAV = '//2026.wav'

def bake(path):
    sc=bpy.context.scene
    obj=bpy.data.objects['techno~']
    keys=obj.data.shape_keys
    with wave.open(str(path),'rb') as stream:
        if stream.getsampwidth()!=2: raise ValueError('Use 16-bit PCM WAV')
        rate=stream.getframerate()
        data=np.frombuffer(stream.readframes(stream.getnframes()),'<i2').reshape(-1,stream.getnchannels()).astype('f')/32768
    fps=sc.render.fps/sc.render.fps_base
    count=round(len(data)*fps/rate)
    if count<3: raise ValueError('Audio too short')
    size=2**round(math.log2(rate*.068))
    bins=np.fft.rfftfreq(size,1/rate)
    window=np.hanning(size)[:,None]
    cuts=[32,154,590,2650,11500]
    masks=[(bins>=l)&(bins<r) for l,r in zip(cuts,cuts[1:])]
    samples=np.pad(data,((size//2,size//2),(0,0)))
    def power(i):
        start=round(i*rate/fps)
        spec=(abs(np.fft.rfft(samples[start:start+size]*window,axis=0))/size)**2
        return [np.sqrt(spec[m].sum(0).mean()) for m in masks]
    signal=np.array([power(i) for i in range(count)])
    floor=np.percentile(signal,12,axis=0)*.75
    peak=np.maximum(.00015,np.percentile(signal,98,axis=0)-floor)
    bands=np.clip((signal-floor)/peak,0,1)
    ed=sc.sequence_editor or sc.sequence_editor_create()
    strips=ed.strips if hasattr(ed,'strips') else ed.sequences
    old=strips.get('techno~ WAV')
    if old: strips.remove(old)
    sound=strips.new_sound('techno~ WAV',str(path),1,1)
    sound.sound.pack() if hasattr(sound.sound,'pack') else bpy.ops.file.pack_all()
    keys.animation_data_clear();obj.animation_data_clear()
    sc.frame_start=1;sc.frame_end=count
    level=np.zeros(4);slow=0;next_blink=1.45;blink=-10
    for i,b in enumerate(bands):
        t=i/fps
        level+=(b-level)*(1-np.exp(-1/(fps*np.where(b>level,[.026,.06,.044,.031],[.125,.24,.175,.112]))))
        bass,body,mid,air=level
        slow+=(mid+.35*body-slow)*(1-math.exp(-1/(fps*.45)))
        if t>next_blink and (b[3]>.64 or t>next_blink+.78):
            blink=t;next_blink=t+2.1+1.65*mid
        pulse=math.exp(-((t-blink-.09)/.077)**2) if t>=blink else 0
        tilt=math.sin(t*1.17)
        weights=[.74*bass+.31*body+.11*mid,.7*body+.23*mid,
                 .53*slow+.31*mid,(.22*air+.6*slow)*(.85+.35*tilt),
                 (.22*air+.6*slow)*(.85-.35*tilt),pulse+.16*air]
        for k,w in zip(list(keys.key_blocks)[1:],weights):
            k.value=min(1,float(w));k.keyframe_insert('value',frame=i+1,group='Expression')
        obj.rotation_euler=(.066*bass-.055+.036*math.sin(t*1.43),.047*math.sin(t*1.34),.31*math.cos(t*.69)+.063*math.sin(t*1.37))
        obj.keyframe_insert('rotation_euler',frame=i+1,group='Pose')
    sc.frame_set(1)
if __name__=='__main__': bake(Path(bpy.path.abspath(WAV)))

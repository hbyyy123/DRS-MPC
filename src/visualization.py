"""Interactive Ghost Race HTML5 replay and 300-DPI Turn 12 telemetry plot."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from .track import WEATHER, TrackModel


def _pack(r: SimpleNamespace) -> list:
    """Pack vehicle trajectory and telemetry samples for browser playback."""
    controls = np.c_[np.rad2deg(r.cmd), r.down, r.drag, 100.0 * r.usage, 100.0 * r.brake]
    states = np.c_[r.t, r.xy, r.yaw, r.v, np.rad2deg(r.wing), r.s]
    return np.c_[states.round(6), np.vstack([controls, controls[-1]]).round(3)].tolist()


def build_replay_html(
    track: TrackModel,
    qpath: SimpleNamespace,
    qual: dict[str, list[SimpleNamespace]],
    races: dict[tuple[str, int], tuple[list[SimpleNamespace], list]],
    standalone: bool = True,
) -> str:
    """Generate interactive Ghost Race & Head-to-Head HTML5 replay widget."""
    s_grid = qpath.s
    if track.is_custom_csv:
        gates = np.linspace(0.0, track.lap, 8)
        sections = [f"Section {i}" for i in range(1, 8)]
    else:
        gates = [0, 450, 1500, 2300, 3240, 3550, 4900, track.lap]
        sections = ["Start to T1", "Esses", "To T11", "Back straight", "T12 apex", "Stadium", "Finish"]

    gate_ids = np.array([int(np.argmin(abs(s_grid - g))) for g in gates])
    for a, b in qual.values():
        assert np.array_equal(a.ds, b.ds) and a.v[0] == b.v[0] and a.wing[0] == b.wing[0]

    payload = dict(
        edges=[e.round(3).tolist() for e in track.edges],
        names=sections,
        gates=gate_ids.tolist(),
        distance=np.r_[0.0, qpath.ds.cumsum()].round(5).tolist(),
        runs={
            sky: [[_pack(r) for r in pair] for pair in (qual[sky], races[sky, 1][0], races[sky, -1][0])]
            for sky in WEATHER
        },
        name="Uploaded circuit" if track.is_custom_csv else "COTA",
    )

    body = r"""<div class="ghost">
<style>
.ghost{font:14px/1.4 system-ui,sans-serif;max-width:975px;background:#101825;color:#e9f1fa;padding:14px;border-radius:12px;color-scheme:dark;font-variant-numeric:tabular-nums}
.ghost [hidden]{display:none!important}.ghost .bar{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.ghost button,.ghost select{font:inherit;background:#202e41;color:#f0f6fc;border:1px solid #40546a;border-radius:6px;padding:6px 9px;cursor:pointer}
.ghost button:hover,.ghost button.active{background:#25475a;border-color:#69cde8}
.ghost strong{font-size:17px;margin-right:auto}.ghost .play{background:#96ebdd;color:#10242b;font-weight:700;min-width:68px}
.ghost input{accent-color:#91eddd;flex:1;min-width:75px}
.ghost .stage{display:grid;grid-template-columns:1.8fr 1fr;gap:9px;margin:10px 0}
.ghost canvas{display:block;width:100%;border-radius:7px;background:#172434}
.ghost .stage canvas{height:100%;object-fit:contain}.ghost .stage .cam{background:#142c29}
.ghost .timing{display:flex;gap:12px;justify-content:space-between;align-items:center;margin:10px 0;flex-wrap:wrap}
.ghost .timing b{font-weight:650;color:#9df0df}.ghost .timing small{font-size:13px;color:#afc0d5}
.ghost .tiles{display:grid;grid-template-columns:repeat(7,1fr);gap:5px}
.ghost .tiles button{padding:6px 1px;font-size:12px;white-space:nowrap}
.ghost .tiles b{display:block;font-size:14px;color:#95eedc}
.ghost .note{margin:6px 0;color:#def5f0;min-height:21px}
.ghost .vals{display:grid;grid-template-columns:1fr repeat(7,1fr);gap:3px;text-align:right;min-width:650px}
.ghost .vals div:nth-child(8n+1){text-align:left;font-weight:700}.ghost .vals div:nth-child(-n+8){color:#abc0d7;font-size:12px}
.ghost .scroll{overflow:auto;padding:7px 0;border-top:1px solid #344359}
.ghost .sidemap{height:100%;width:100%}.ghost .trace{margin-top:5px;cursor:crosshair}
@media(max-width:750px){.ghost .tiles{grid-template-columns:repeat(4,1fr)}.ghost{font-size:12px}}
</style>
<div class="bar"><strong></strong><select aria-label="Session"><option>Ghost Race</option><option>Race</option></select>
<select aria-label="Weather"></select><select aria-label="Grid" hidden><option>DRS left</option><option>DRS right</option></select>
<select aria-label="Camera"><option>Trackside</option><option>Full circuit</option></select></div>
<div class="timing"><small></small><b></b><b></b></div>
<div class="stage"><canvas class="cam" width="1200" height="480"></canvas><canvas class="sidemap" width="680" height="272"></canvas></div>
<div class="bar"><button class="play">Play</button><button>Reset</button><button>Turn 1</button><button>Back straight</button>
<input aria-label="Time" type="range" min="0" step=".001" value="0"><output></output>
<select aria-label="Rate"><option>0.25×</option><option selected>1×</option><option>2×</option><option>5×</option></select></div>
<div class="timing"><small class="scope"></small><small>Grip use = combined tire force / available grip</small></div>
<div class="scroll"><div class="vals"></div></div>
<div class="analysis">
<div class="bar" style="margin:7px 0">Time gained by MPC in each section <small> · Select a section to inspect it</small></div>
<div class="tiles"></div><div class="note"></div>
<canvas class="trace" width="1760" height="195" aria-label="Cumulative time saved by MPC in milliseconds"></canvas>
</div>
<script>
(()=>{
const root=document.currentScript.parentElement, data=__DATA__;
const one=s=>root.querySelector(s), all=s=>root.querySelectorAll(s);
const [session,sky,grid,view,rate]=all('select'), [play,reset,turn,back]=all('button');
const slider=one('input'), ctx=one('.cam').getContext('2d'), map=one('.sidemap').getContext('2d');
const graph=one('.trace').getContext('2d'), colors=['#67d2ff','#ff9c64'], names=['DRS','MPC'];
const gates=data.gates, N=gates.at(-1), outline=data.edges;
const xs=outline[0].map(p=>p[0]), ys=outline[0].map(p=>p[1]);
const width=Math.max(...xs)-Math.min(...xs), height=Math.max(...ys)-Math.min(...ys);
const mid=[Math.min(...xs)+width/2,Math.min(...ys)+height/2];
Object.keys(data.runs).forEach(label=>sky.add(new Option(label)));
const signed=(x,d=1)=>(x>0?' +':' ')+x.toFixed(d);
let ghost,pair,tracks,time,duration,clock,playing=false,raf,split,times,focus;
function index(r,x,k){
 let i=0,j=r.length-1;
 while(j-i>1){const m=(i+j)>>1;if(r[m][k]<=x)i=m;else j=m}
 return i;
}
function pose(rows,t){
 const i=index(rows,t,0),a=rows[i],b=rows[i+1];
 const f=Math.min(1,(t-a[0])/(b[0]-a[0])), h=f*(2*a[4]+f*(b[4]-a[4]))/(a[4]+b[4]);
 const row=a.map((x,k)=>k>6?x:x+(b[k]-x)*(k===4||k===0?f:h));
 row.push(data.distance[i]+h*(data.distance[i+1]-data.distance[i]));
 return row;
}
function poly(points,offset=0){
 const p=new Path2D();points.forEach(q=>p.lineTo(q[offset],q[offset+1]));return p;
}
const sides=outline.map(e=>poly(e)), road=new Path2D();
sides.forEach(p=>road.addPath(p));
function car(row,color,scale){
 const [,x,y,angle]=row;
 ctx.save();ctx.translate(x,y);ctx.rotate(angle);
 if(scale<2)ctx.scale(5/scale,5/scale);
 ctx.fillStyle='#070b11';
 for(const axle of [-1.55,1.48])for(const y of [-1,.58])ctx.fillRect(axle-.43,y,.86,.42);
 ctx.fillStyle=color;
 ctx.fillRect(-2.7,-.95,.35,1.9);ctx.fillRect(2.29,-.96,.41,1.92);
 ctx.beginPath();
 for(const [u,v] of [[-2.42,-.3],[-.85,-.72],[.7,-.65],[1.35,-.28],[2.52,-.13],[2.52,.13],[1.35,.28],[.7,.65],[-.85,.72],[-2.42,.3]])ctx.lineTo(u,v);
 ctx.fill();ctx.fillStyle='#102037';ctx.beginPath();ctx.ellipse(.24,0,.53,.3,0,0,Math.PI*2);ctx.fill();
 ctx.fillStyle='#fff';ctx.fillRect(-1.9,-.09,1.4,.18);ctx.restore();
}
function paintRoad(cars){
 const [a,b]=cars, overview=view.selectedIndex===1;
 const distance=Math.hypot(a[1]-b[1],a[2]-b[2]);
 const scale=overview?Math.min(1080/width,430/height):Math.min(32,380/(distance+5));
 const center=overview?mid:[(a[1]+b[1])/2,(a[2]+b[2])/2];
 ctx.clearRect(0,0,1200,480);ctx.save();ctx.translate(600,240);ctx.scale(scale,-scale);
 if(!overview)ctx.rotate(-a[3]);
 ctx.translate(-center[0],-center[1]);ctx.fillStyle='#404e5f';ctx.fill(road,'evenodd');
 ctx.strokeStyle='#d5e2eb';ctx.lineWidth=Math.max(.12,1/scale);sides.forEach(p=>ctx.stroke(p));
 ctx.strokeStyle='white';ctx.lineWidth=Math.max(.2,2/scale);ctx.stroke(poly(outline.map(e=>e[0])));
 tracks.forEach((p,i)=>{
   ctx.strokeStyle=colors[i];ctx.lineWidth=Math.max(.08,1.9/scale);
   ctx.setLineDash(i?[Math.max(.6,5/scale),Math.max(.45,3/scale)]:[]);ctx.stroke(p)
 });
 ctx.setLineDash([]);
 cars.forEach((row,i)=>{
   ctx.globalAlpha=ghost?.69:1;
   if(ghost||time<=pair[i].at(-1)[0])car(row,colors[i],scale);
 });
 ctx.restore();
 if(ghost&&!overview){
   const gap=b[12]-a[12],mag=Math.min(145,750/Math.max(1,Math.abs(gap)));
   ctx.fillStyle='#0c1526';ctx.fillRect(0,390,1200,90);
   ctx.fillStyle='#cad9e9';ctx.font='23px system-ui';ctx.textAlign='center';
   ctx.fillText('Along line   ·   '+Math.abs(gap).toFixed(2)+' m   ·   '+(mag/scale).toFixed(1)+'×',600,421);
   ctx.fillStyle='#74879a';ctx.fillRect(105,453,990,2);
   for(let i=0;i<2;i++){
     const x=600+(i-.5)*gap*mag;ctx.fillStyle=colors[i];ctx.fillRect(x-4,438,8,32);
     ctx.textAlign=(i===Number(gap>=0))?'left':'right';ctx.fillText(names[i],x+(ctx.textAlign==='left'?17:-17),463);
   }
 }
}
function paintMap(cars){
 map.clearRect(0,0,680,272);map.save();map.translate(340,139);
 const z=Math.min(604/width,217/height);
 map.scale(z,-z);map.translate(-mid[0],-mid[1]);
 map.lineWidth=7/z;map.lineJoin='round';map.strokeStyle='#53687f';map.stroke(tracks[0]);
 if(ghost){
   map.strokeStyle='#91edde';map.lineWidth=9/z;
   map.stroke(poly(pair[0].slice(gates[focus],gates[focus+1]+1),1));
 }
 cars.forEach((r,i)=>{
   map.fillStyle=colors[i];map.beginPath();map.arc(r[1],r[2],(i?7:13)/z,0,Math.PI*2);map.fill()
 });
 map.restore();map.fillStyle='#e7f3fa';map.font='bold 23px system-ui';
 map.fillText(ghost?data.names[focus]:'Race',17,32);
}
function plot(i){
 const g=graph, hi=Math.max(1,...times), lo=Math.min(0,...times);
 const x=k=>34+1692*k/N, y=v=>161-111*(v-lo)/(hi-lo);
 g.clearRect(0,0,1760,195);g.fillStyle='#293e50';
 g.fillRect(x(gates[focus]),42,x(gates[focus+1])-x(gates[focus]),122);
 g.font='24px system-ui';g.fillStyle='#d1e3f3';
 g.fillText('Cumulative gain at matched station  ·  DRS − MPC',32,30);
 g.textAlign='right';g.fillText('Lap  '+signed(times[N],2)+' ms',1726,30);g.textAlign='left';
 g.strokeStyle='#526d84';g.lineWidth=1;
 gates.forEach(k=>{g.fillRect(x(k),157,1,9);g.textAlign=k===0?'left':k===N?'right':'center';
   g.fillText(Math.round(pair[0][k][6])+' m',x(k),189)});
 g.textAlign='left';g.beginPath();times.forEach((v,k)=>g.lineTo(x(k),y(v)));
 g.strokeStyle='#92edde';g.lineWidth=4;g.stroke();
 g.fillStyle='#ffb981';g.fillRect(x(i)-1.5,42,3,124);g.beginPath();g.arc(x(i),y(times[i]),8,0,Math.PI*2);g.fill();
}
const values=one('.vals');
for(const h of ['Car','km/h','Target °','Actual °','Down N','Drag N','Grip %','Brake %',...Array(16).fill('')]){
 const cell=document.createElement('div');cell.textContent=h;values.append(cell)
}
function telemetry(rows){
 rows.forEach((r,i)=>{
   const cells=[names[i],(r[4]*3.6).toFixed(2),r[7].toFixed(1),r[5].toFixed(1),Math.round(r[8]),Math.round(r[9]),r[10].toFixed(1),r[11].toFixed(1)];
   cells.forEach((v,k)=>{const cell=values.children[8+8*i+k];cell.style.color=colors[i];cell.textContent=v})
 })
}
function explain(a,b){
 const drag=a[9]-b[9], dv=(b[4]-a[4])*3.6, wing=a[5]-b[5];
 const speed='MPC speed difference '+signed(dv,2)+' km/h.';
 if(wing>1 && drag>5 && b[10]<92 && b[11]<5)
   return 'MPC trims the wing with grip in reserve. Drag falls by '+Math.round(drag)+' N. '+speed;
 if(b[11]>5 && b[5]>30)
   return 'Under braking the wing is high. Tire force must cover both braking and turning. '+speed;
 if(Math.abs(wing)<.5 && Math.abs(dv)<.05)
   return 'The wings and speeds match here. Any lead was built earlier in the lap.';
 if(Math.abs(wing)<.5)
   return 'Similar wing angles here. Earlier acceleration still affects the speed gap. '+speed;
 if(b[8]>a[8]+15 && b[5]>a[5])
   return 'MPC adds '+Math.round(b[8]-a[8])+' N of downforce, increasing the tire force limit. '+speed;
 return 'The actuator is rate limited. Compare target and actual angles as the cars approach the next turn. '+speed;
}
function draw(){
 const cars=pair.map(r=>pose(r,time)), [a,b]=cars;
 const i=time>=pair[0][N][0]?N:index(pair[0],time,0);
 const finish=pair[0][N][0]-pair[1][N][0], gap=ghost?b[12]-a[12]:b[6]-a[6];
 focus=gates.slice(1).findIndex(k=>k>i);if(focus<0)focus=gates.length-2;
 paintRoad(cars);paintMap(cars);
 const [lead,gain]=all('.timing b');
 one('.timing small').textContent=ghost?'Same line · independent solo laps':'Shared clock · opponent-aware paths';
 lead.textContent=time>=Math.min(...pair.map(r=>r[N][0]))?
    names[Number(finish>0)]+' wins by '+Math.abs(finish*1000).toFixed(2)+' ms':
    Math.abs(gap)<.005?'Level':names[Number(gap>0)]+' leads by '+Math.abs(gap).toFixed(2)+' m';
 gain.textContent=ghost?'Cumulative '+signed(times[i],2)+' ms':'';
 one('.scope').textContent=ghost?'Both cars at '+Math.round(pair[0][i][6])+' m · map station':'Both cars at '+time.toFixed(2)+' s';
 if(ghost){
   const rows=pair.map(r=>r[i]);telemetry(rows);
   one('.note').textContent=explain(...rows);plot(i);
   [...one('.tiles').children].forEach((button,k)=>button.classList.toggle('active',focus===k));
 }else telemetry(cars);
 one('output').textContent=time.toFixed(2)+' / '+duration.toFixed(2)+' s';slider.value=time;
}
function pause(){cancelAnimationFrame(raf);playing=false;play.textContent='Play'}
function seek(t){pause();time=t;draw()}
function jump(s){seek(pair[0][index(pair[0],s,6)][0])}
function load(){
 ghost=session.selectedIndex===0;grid.hidden=ghost;one('.analysis').hidden=!ghost;
 one('strong').textContent=data.name+'  /  '+(ghost?'Qualifying':'Standing start');
 pair=data.runs[sky.value][ghost?0:1+grid.selectedIndex];tracks=pair.map(r=>poly(r,1));
 duration=Math.max(...pair.map(r=>r[N][0]));slider.max=duration;
 times=pair[0].map((r,i)=>1000*(r[0]-pair[1][i][0]));
 one('.tiles').replaceChildren();
 data.names.forEach((name,k)=>{
   const tile=document.createElement('button'),gain=times[gates[k+1]]-times[gates[k]];
   tile.innerHTML=name+'<b>'+signed(Math.abs(gain)<.005?0:gain,2)+' ms</b>';
   tile.onclick=()=>seek(pair[0][gates[k]][0]);one('.tiles').append(tile)
 });
 if(ghost)jump(data.name==='COTA'?3130:pair[0][gates[3]][6]);else seek(0);
}
function frame(now){
 if(!playing||!root.isConnected)return;
 time=Math.min(duration,time+(now-clock)*.001*parseFloat(rate.value));clock=now;draw();
 if(time>=duration)pause();else raf=requestAnimationFrame(frame)
}
play.onclick=()=>{if(playing)return pause();if(time>=duration)time=0;playing=true;play.textContent='Pause';clock=performance.now();raf=requestAnimationFrame(frame)};
slider.oninput=()=>seek(duration-slider.value<.0011?duration:+slider.value);
reset.onclick=()=>seek(0);
turn.onclick=()=>{view.selectedIndex=0;jump(data.name==='COTA'?337:pair[0][gates[1]][6])};
back.onclick=()=>{view.selectedIndex=0;jump(data.name==='COTA'?3130:pair[0][gates[3]][6])};
if(data.name!=='COTA'){turn.textContent='First split';back.textContent='Mid-lap'}
one('.trace').onclick=e=>{const k=Math.round(N*Math.min(1,Math.max(0,(1760*e.offsetX/e.target.clientWidth-34)/1692)));seek(pair[0][k][0])};
session.onchange=sky.onchange=grid.onchange=load;view.onchange=draw;load();
})();
</script></div>""".replace("__DATA__", json.dumps(payload, separators=(",", ":")))

    if standalone:
        return (
            "<!doctype html><meta charset=\"utf-8\"><title>DRS-MPC COTA Replay</title>"
            "<style>body{background:#101a29;max-width:1005px;margin:16px auto;padding:0 12px}</style>"
            + body
        )
    return body


def plot_turn12_telemetry(
    track: TrackModel,
    qpath: SimpleNamespace,
    qual: dict[str, list[SimpleNamespace]],
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot 5-panel aligned Dry qualifying telemetry approaching Turn 12 (or sharpest corner)."""
    s_grid = qpath.s
    drs, mpc = qual["Dry"]
    apex = int(np.argmax(np.where((s_grid > 3350) & (s_grid < 3600), qpath.k, 0.0))) if not track.is_custom_csv else int(np.argmax(qpath.k))
    focus = float(s_grid[apex])

    colors = ["#1769a5", "#cc4e16"]
    drivers = ("DRS", "MPC")
    fig, axes = plt.subplots(5, 1, figsize=(11, 9), sharex=True, layout="constrained")
    window = (max(0.0, focus - 700.0), min(track.lap, focus + 105.0))
    for r, c, name in zip((drs, mpc), colors, drivers):
        axes[0].plot(s_grid, np.rad2deg(r.wing), color=c, lw=2, label=name + " actual")
        axes[0].step(s_grid[:-1], np.rad2deg(r.cmd), where="post", color=c, lw=1.3, ls=":", label=name + " target")
        axes[1].plot(s_grid[:-1], r.down / 1000.0, color=c, lw=2)
        axes[1].plot(s_grid[:-1], r.drag / 1000.0, color=c, ls="--", lw=1.5)
        axes[2].plot(s_grid[:-1], 100.0 * r.usage, color=c, lw=1.9)
        axes[2].plot(s_grid[:-1], 100.0 * r.brake, color=c, ls="--", lw=1.3)

    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    axes[3].plot(s_grid, 3.6 * (mpc.v - drs.v), color="#00766e", lw=2)
    axes[3].axhline(0.0, color="#8f9fa9", lw=0.7)
    axes[4].plot(s_grid, 1000.0 * (drs.t - mpc.t), color="#00766e", lw=2)
    axes[4].set_xlabel("Centerline station (m)   /   vertical line marks the apex")

    labels = [
        "Wing (°)",
        "Downforce (kN)\nDashed: drag",
        "Grip used (%)\nDashed: brake",
        "MPC − DRS\n(km/h)",
        "Cumulative\ngain (ms)",
    ]
    for ax, label in zip(axes, labels):
        ax.axvline(focus, color="#707d89", ls=":", lw=1)
        ax.set_xlim(*window)
        ax.set_ylabel(label, fontsize=10)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)

    visible = (s_grid >= window[0]) & (s_grid <= window[1])
    gain = 1000.0 * (drs.t - mpc.t)[visible]
    axes[4].set_ylim(gain.min() - 1.0, gain.max() + 1.0)
    fig.suptitle(
        "Dry qualifying   /   " + ("Turn 12 approach" if not track.is_custom_csv else "Highest-curvature corner"),
        fontsize=15,
        weight="bold",
    )
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig

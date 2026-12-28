"""Writes a self-contained 3D viewer (no downloads) with a cutaway slider."""
import base64
import json

import numpy as np

PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Ribs inside the part</title>
<style>body{margin:0;font:15px system-ui;background:#f4f4f2;color:#222;display:flex;flex-direction:column;height:100vh}
canvas{flex:1;min-height:0;width:100%;touch-action:none;cursor:grab}form,p{margin:0;padding:10px 16px;display:flex;gap:16px;flex-wrap:wrap;align-items:center}
input[type=range]{flex:1;min-width:160px}</style>
<p id="t"></p><canvas id="c" aria-label="3D cutaway of the part; drag to rotate, scroll to zoom"></canvas>
<form><label for="ax">Cut along</label><select id="ax"><option value="2">height (Z)</option><option value="1">Y</option><option value="0">X</option></select>
<input type="range" id="cut" min="0" max="1000" value="520" aria-label="Cut position"><label><input type="checkbox" id="sk"> hide outer skin</label></form>
<script>const R=__REP__,B=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const P=[B("__OUT__"),B("__CAV__")],$=i=>document.getElementById(i);
$('t').textContent=`${R.mass_g} g, goal: ${R.goal}. `+R.cases.filter(c=>c.name!=='skin push').map(c=>`${c.name}: ${c.stiffness_vs_baseline.toFixed(2)}x the stiffness of ${R.baseline}`).join('  |  ');
let lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];for(let i=0;i<P[0].length;i++){lo[i%3]=Math.min(lo[i%3],P[0][i]);hi[i%3]=Math.max(hi[i%3],P[0][i])}
const mid=lo.map((v,i)=>(v+hi[i])/2),rad=Math.hypot(...lo.map((v,i)=>hi[i]-v))/2,cv=$('c'),g=cv.getContext('webgl',{antialias:true,preserveDrawingBuffer:true});
const sh=(t,s)=>{const o=g.createShader(t);g.shaderSource(o,s);g.compileShader(o);return o},pr=g.createProgram();
g.attachShader(pr,sh(g.VERTEX_SHADER,`attribute vec3 p,n;uniform mat3 r;uniform vec3 m;uniform vec2 s;varying vec3 w,N;void main(){w=p;N=r*n;vec3 q=r*(p-m);gl_Position=vec4(q.xy*s,-q.z*.2*min(s.x,s.y),1.);}`));
g.attachShader(pr,sh(g.FRAGMENT_SHADER,`precision mediump float;varying vec3 w,N;uniform vec3 a;uniform float d;void main(){if(dot(w,a)>d)discard;
if(!gl_FrontFacing){gl_FragColor=vec4(.85,.35,.19,1.);return;}float l=.45+.55*max(dot(normalize(N),normalize(vec3(.3,.5,.8))),0.);gl_FragColor=vec4(vec3(.36,.66,.58)*l,1.);}`));
g.linkProgram(pr);g.useProgram(pr);const U=k=>g.getUniformLocation(pr,k),bufs=P.map(v=>{const n=new Float32Array(v.length);for(let i=0;i<v.length;i+=9){
const a=[v[i+3]-v[i],v[i+4]-v[i+1],v[i+5]-v[i+2]],b=[v[i+6]-v[i],v[i+7]-v[i+1],v[i+8]-v[i+2]],c=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],l=Math.hypot(...c)||1;
for(let k=0;k<9;k++)n[i+k]=c[k%3]/l}return[v,n].map(d=>{const b=g.createBuffer();g.bindBuffer(g.ARRAY_BUFFER,b);g.bufferData(g.ARRAY_BUFFER,d,g.STATIC_DRAW);return b})});
let yaw=-.35,pit=-.75,zoom=1;function draw(){const D=devicePixelRatio||1;cv.width=cv.clientWidth*D;cv.height=cv.clientHeight*D;g.viewport(0,0,cv.width,cv.height);g.clearColor(0,0,0,0);
g.clear(16640);g.enable(g.DEPTH_TEST);const c=Math.cos(yaw),s=Math.sin(yaw),C=Math.cos(pit),S=Math.sin(pit);
g.uniformMatrix3fv(U('r'),false,[c,s*C,s*S,-s,c*C,c*S,0,-S,C]);g.uniform3fv(U('m'),mid);const k=zoom/rad/1.05,A=cv.width/cv.height;g.uniform2f(U('s'),A>1?k/A:k,A>1?k:k*A);
const x=+$('ax').value,a=[0,0,0];a[x]=1;g.uniform3fv(U('a'),a);g.uniform1f(U('d'),lo[x]+(hi[x]-lo[x])*($('cut').value/1000)*1.0001+1e-4);
P.forEach((v,i)=>{if(i==0&&$('sk').checked)return;bufs[i].forEach((b,j)=>{const l=g.getAttribLocation(pr,j?'n':'p');g.bindBuffer(g.ARRAY_BUFFER,b);g.enableVertexAttribArray(l);g.vertexAttribPointer(l,3,g.FLOAT,false,0,0)});g.drawArrays(g.TRIANGLES,0,v.length/3)})}
let q=null;cv.onpointerdown=e=>{q=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointerup=()=>q=null;cv.onpointermove=e=>{if(!q)return;yaw+=(e.clientX-q[0])*.008;pit+=(e.clientY-q[1])*.008;q=[e.clientX,e.clientY];draw()};
cv.addEventListener('wheel',e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*.001);draw()},{passive:false});['ax','cut','sk'].forEach(i=>$(i).oninput=draw);onresize=draw;draw();</script></html>'''


def write(path, outer, cavity, report):
    b = lambda t: base64.b64encode(np.asarray(t, '<f4').tobytes()).decode()
    page = PAGE.replace('__REP__', json.dumps(report).replace('<', '\\u003c')).replace('__OUT__', b(outer)).replace('__CAV__', b(cavity))
    path.write_text(page, encoding='utf-8')

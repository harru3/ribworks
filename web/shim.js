// Web version: answers the page's requests here instead of a server on the PC.
(()=>{const real=window.fetch.bind(window),S={state:'idle'};let w,ok,start,lines=[],files={},part=null,name='part',mode='',up=false;
const J=(o,c=200)=>new Response(JSON.stringify(o),{status:c,headers:{'Content-Type':'application/json'}});
const boot=()=>{up=false;w=new Worker('worker.mjs',{type:'module'});ok=new Promise(r=>{w.onmessage=e=>{const d=e.data;
if(d.line!==undefined)lines.push(d.line);else if(d.ready){up=true;window.ribGPU=d;r()}else if(d.broken){S.state='failed';S.error='The engine did not load: '+d.broken}
else if(d.lost&&S.state==='running'){S.state='failed';S.error='The graphics chip stopped responding. Try Quick detail.';w.terminate();boot()}
else if(d.failed){S.state='failed';S.error=d.failed}else if(d.files){files=d.files;S.state='done'}}})};boot();
/* same rules as progress() in server.py */
const progress=()=>{const n=lines.filter(l=>l.startsWith('search ')).length,a=lines.map(l=>l.startsWith('part ')).lastIndexOf(true);let lo=.02,hi=.95,share=0,text=up?'Setting up':'Loading the engine (first time only)';
if(mode==='weight'){lo=.4;if(a<0)return[.02+.036*Math.min(n,10),up?`Trying different weights, number ${n+1}`:text]}else{const k=lines.filter(l=>/^\w+ method: safety/.test(l)).length,N=mode==='strength'||mode==='toughness'?3:1;lo=.02+.93*k/N;hi=.02+.93*Math.min(k+1,N)/N}
for(const l of lines.slice(Math.max(a,0))){const m=l.match(/^\s*step\s+(\d+)\/(\d+)/);if(l.startsWith('growing'))[share,text]=[.07,'Finding the load paths'];else if(m)[share,text]=[.25+.5*m[1]/m[2],`Growing ribs, step ${m[1]} of ${m[2]}`];
else if(l.startsWith('checking'))[share,text]=[.77,'Testing the finished ribs'];else if(l.startsWith('comparing'))[share,text]=[.87,'Comparing with a thicker shell']}return[lo+(hi-lo)*share,text]};
window.fetch=async(u,o)=>{if(typeof u!=='string'||u[0]!=='/')return real(u,o);const p=u.split('?')[0];
if(p==='/printers')return J([]);if(p.startsWith('/example/'))return real('.'+p+'.stl');
if(p==='/part')return new Response(part);
if(p==='/run'){if(S.state==='running')return J({error:'A run is already going. Stop it first.'},400);const d=JSON.parse(o.body);name=(d.name||'part').replace(/[^A-Za-z0-9_-]+/g,'_').slice(0,40);mode=d.job.mode;lines=[];files={};S.state='running';S.error='';start=Date.now();ok.then(()=>w.postMessage({run:o.body}));return J({ok:true})}
if(p==='/stop'){if(S.state==='running'){w.terminate();S.state='failed';S.error='Stopped.';boot()}return J({ok:true})}
if(p==='/status'){if(S.state==='idle')return J({state:'idle'});const[g,t]=progress(),s={state:S.state,seconds:Math.round((Date.now()-start)/1000),log:lines.slice(-12),progress:g,stage:t};
if(S.state==='failed')s.error=S.error;if(S.state==='done'){s.report=JSON.parse(new TextDecoder().decode(files['report.json']));s.files=Object.keys(files)}return J(s)}
if(p.startsWith('/file/')){const f=files[p.slice(6)];return f?new Response(f):J({error:'not found'},404)}return real(u,o)};
document.addEventListener('click',e=>{const a=e.target.closest&&e.target.closest('a[href^="/file/"]');if(!a)return;e.preventDefault();const[p,q]=a.getAttribute('href').split('?as='),l=document.createElement('a');l.href=URL.createObjectURL(new Blob([files[p.slice(6)]]));l.download=`${name}_${q||p.slice(6)}${q?'.3mf':''}`;l.click();setTimeout(()=>URL.revokeObjectURL(l.href),5000)})})();

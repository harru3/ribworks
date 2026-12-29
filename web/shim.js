// Web version: answers the page's requests here instead of a server on the PC.
window.ribGPU=null; // not known yet; {chip:true|false} once the engine is up
(()=>{const real=window.fetch.bind(window),S={state:'idle'};let w,ok,start,lines=[],files={},part=null,name='part',mode='',up=false,at=[],job={},wait=null;
const J=(o,c=200)=>new Response(JSON.stringify(o),{status:c,headers:{'Content-Type':'application/json'}});
const boot=()=>{up=false;w=new Worker('worker.mjs',{type:'module'});ok=new Promise(r=>{w.onmessage=e=>{const d=e.data;
if(d.safety!==undefined){const f=wait;wait=null;f&&f(d)}else if(d.line!==undefined){lines.push(d.line);at.push(Date.now())}else if(d.ready){up=true;ready=Date.now();window.ribGPU=d;r()}else if(d.broken){S.state='failed';S.error='The engine did not load: '+d.broken}
else if(d.lost&&S.state==='running'){S.state='failed';S.error='The graphics chip stopped responding. Try Quick detail.';w.terminate();boot()}
else if(d.failed){S.state='failed';S.error=d.failed}else if(d.files){files=d.files;learn();S.state='done'}}})};boot();
/* time left. SEC: seconds each stage took on a Snapdragon laptop, measured 2026-12-27: setup, stress lines, one step, tidy-up, check, comparison, steps */
const SEC={quick:[2.4,6,.93,2,4,6,30,.6],medium:[3.8,8.5,1.35,3.4,6,8.5,40,1],fine:[7,15,2.5,6.3,11,16,40,2]};let ready=0;
const key=()=>'ribworks-speed-'+(window.ribGPU?.chip?'gpu':'cpu'),saved=()=>{try{return+localStorage[key()]||0}catch{return 0}};
const twice=()=>/, first at/.test(lines[0]||'');
const marks=(kind,compare,q=job.quality)=>{const[s,p,i,f,c,m,N,w]=SEC[q],n=kind==='refine'?16:kind==='clean'?12:N,a=[0,s];if(kind==='pattern'){for(let k=1;k<=24;k++)a.push(s+w*k);return a}if(kind==='shell')a.push(s+1);else if(kind==='limit'){/* normal prints, 160 steps on big cubes, 40 on small ones, then 4 tests of the finished ribs */const z={quick:.6,medium:1,fine:2}[q];a[1]=72*z;for(let k=1;k<=160;k++)a.push(a[1]+k*.15*z);const e=a.at(-1);for(let k=1;k<=40;k++)a.push(e+k*.6*z);const v=a.at(-1);for(let k=1;k<=8;k++)a.push(v+Math.min(k,4)*25*z)}else if(kind==='light'){/* 10 normal prints, then steps, then 24 rounds of trimming */a[1]+=10*i;for(let k=1;k<=n;k++)a.push(a[1]+k*i*1.3);const e=a.at(-1);for(let k=1;k<=24;k++)a.push(e+k*i*1.6)}else{for(let k=1;k<=n;k++)a.push(s+(kind==='lines'?p:0)+k*i);a.push(a.at(-1)+f)}a.push(a.at(-1)+c);if(compare)a.push(a.at(-1)+m);return a};
const pace=()=>{let past=0,from=0;const ends=l=>/^(refining|pattern ready|\w+ method: safety)/.test(l),found=lines.filter(ends),H=job.method==='homogenization'&&mode!=='weight',ribs=H?[['pattern',false],['clean',true],...(mode==='strength'||mode==='toughness'?[['clean',true],['shell',true]]:[])]:null;lines.forEach((l,i)=>{if(ends(l))from=i+1});let todo;
const lim=mode==='weight'&&job.method==='limit'&&job.loads.length===1;if(mode==='weight')todo=[[lim?'limit':'light',true]];else if(H)todo=ribs;else if(twice())todo=[['lines',false,'medium'],['refine',true]];else todo={stiffness:['lines'],strength:['ribs','lines','shell'],toughness:['ribs','ribs','shell']}[mode].map(k=>[k,true]);
todo=todo.map(x=>marks(...x));const k=found.length;for(const a of todo.slice(0,k))past+=a.at(-1);const m=todo[k]||[0];let j=0,last=k?from-1:-1;const chk=m.length-3;
lines.slice(from).forEach((l,i)=>{const s=l.match(/^\s*(step|pattern|polish)\s+(\d+)\//),n=l.startsWith('growing')?1:s?1+ +s[2]+(s[1]==='polish'?lim?200:SEC[job.quality][6]:0):l.startsWith('checking')?chk:l.startsWith('comparing')?chk+1:0;if(n>j){j=n;last=from+i}});
return{past:past+m[j],next:(m[j+1]??m[j])-m[j],left:todo.slice(k).reduce((t,a)=>t+a.at(-1),0)-m[j],took:last<0?0:(at[last]-Math.max(start,ready))/1000,when:last<0?Math.max(start,ready):at[last]}};
const speed=p=>{const s=saved()||(window.ribGPU?.chip?1:0);return s?(s*15+p.took)/(15+p.past):p.past>5?p.took/p.past:0};
const left=()=>{if(!up)return;const p=pace(),k=speed(p);if(k)return Math.max(k*p.left-(Date.now()-p.when)/1000,k*(p.left-.9*p.next))};
const learn=()=>{const p=pace();if(p.past>5)try{localStorage[key()]=Math.min(100,Math.max(.05,p.took/p.past))}catch{}};
/* same rules as progress() in server.py */
const progress=()=>{let a=lines.map(l=>l.startsWith('part ')).lastIndexOf(true);const n=lines.filter(l=>l.startsWith('search: ')).length;let lo=.2,hi=.95,share=0,text=up?'Setting up':'Loading the engine (first time only)';
const pt=lines.filter(l=>l.startsWith('  pattern'));if(pt.length&&!lines.includes('pattern ready')){const m=pt.at(-1).match(/(\d+)\/(\d+)/),b=.2;return[b+(.4-b)*m[1]/m[2],`Finding the best pattern, step ${m[1]} of ${m[2]}`]}
const ends=lines.flatMap((l,i)=>/^\w+ method: safety/.test(l)?[i]:[]),N=mode==='strength'||mode==='toughness'?3:1;
if(mode==='weight'&&a<0)return[.1+.005*Math.min(n,19),up?`Trying normal prints, number ${n+1}`:text];{const k=Math.min(ends.length,N-1);if(N===1&&twice()){const r=lines.some(l=>l.startsWith('refining'));lo=r?.5:.2;hi=r?.95:.6}else{const s=pt.length?.4:.2;lo=s+(.95-s)*k/N;hi=s+(.95-s)*(k+1)/N}if(N>1&&ends.length&&ends.length<N)a=Math.max(a,ends.at(-1))}
for(const l of lines.slice(Math.max(a,0))){const m=l.match(/^\s*step\s+(\d+)\/(\d+)/);if(l.startsWith('growing'))[share,text]=[.07,'Finding the load paths'];else if(m)[share,text]=[.25+(mode==='weight'?.25:.5)*m[1]/m[2],`Growing ribs, step ${m[1]} of ${m[2]}`];else if(l.startsWith('  polish')){const t=l.match(/(\d+)\/(\d+)/);if(t)[share,text]=[.5+.25*t[1]/t[2],`Trimming, step ${t[1]} of ${t[2]}`]}
else if(l.startsWith('checking'))[share,text]=[.77,'Testing the finished ribs'];else if(l.startsWith('comparing'))[share,text]=[.87,'Comparing with a thicker shell']}return[lo+(hi-lo)*share,text]};
window.fetch=async(u,o)=>{if(typeof u!=='string'||u[0]!=='/')return real(u,o);const p=u.split('?')[0];
if(p==='/printers')return J([]);if(p.startsWith('/example/'))return real('.'+p+'.stl');
if(p==='/part')return new Response(part);
if(p==='/run'){if(S.state==='running')return J({error:'A run is already going. Stop it first.'},400);const d=JSON.parse(o.body);name=(d.name||'part').replace(/[^A-Za-z0-9_-]+/g,'_').slice(0,40);mode=d.job.mode;job=d.job;lines=[];at=[];files={};S.state='running';S.error='';start=Date.now();ok.then(()=>w.postMessage({run:o.body}));return J({ok:true})}
if(p==='/orient'){if(S.state==='running'||wait)return J({error:'Busy. Try again in a moment.'},400);await ok;const d=await new Promise(r=>{wait=r;w.postMessage({orient:o.body})});return d.safety?J({safety:d.safety}):J({error:d.why},400)}
if(p==='/stop'){if(S.state==='running'){w.terminate();S.state='failed';S.error='Stopped.';boot()}return J({ok:true})}
if(p==='/status'){if(S.state==='idle')return J({state:'idle'});const[g,t]=progress(),s={state:S.state,seconds:Math.round((Date.now()-start)/1000),log:lines.slice(-12),progress:g,stage:t,left:S.state==='running'?left():undefined};
if(S.state==='failed')s.error=S.error;if(S.state==='done'){s.report=JSON.parse(new TextDecoder().decode(files['report.json']));s.files=Object.keys(files)}return J(s)}
if(p.startsWith('/file/')){const f=files[p.slice(6)];return f?new Response(f):J({error:'not found'},404)}return real(u,o)};
document.addEventListener('click',e=>{const a=e.target.closest&&e.target.closest('a[href^="/file/"]');if(!a)return;e.preventDefault();const[p,q]=a.getAttribute('href').split('?as='),l=document.createElement('a');l.href=URL.createObjectURL(new Blob([files[p.slice(6)]]));l.download=`${name}_${q||p.slice(6)}${q?'.3mf':''}`;l.click();setTimeout(()=>URL.revokeObjectURL(l.href),5000)})})();

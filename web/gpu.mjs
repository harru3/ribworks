// The solver of ribengine/fem.py on the graphics chip: conjugate gradients with a multigrid preconditioner.
// Four load cases are solved at once: every value is a vec4, one number per load. Layout as in NumPy: [component][x][y][z].
const HEAD = `struct Q{N:vec4i,C:vec4i,w:vec4f};@group(0)@binding(0)var<uniform> q:Q;
fn nd(p:vec3i)->i32{return (p.x*(q.N.y+1)+p.y)*(q.N.z+1)+p.z;}
fn el(e:vec3i)->i32{return (e.x*q.N.y+e.y)*q.N.z+e.z;}
fn nc(p:vec3i)->i32{return (p.x*(q.C.y+1)+p.y)*(q.C.z+1)+p.z;}
fn co(c:i32)->vec3i{return vec3i(c>>2,(c>>1)&1,c&1);}
fn at(i:i32)->vec3i{let a=q.N.z+1;let b=q.N.y+1;return vec3i(i/(a*b),(i/a)%b,i%a);}
`;
const RO = 'var<storage,read>', RW = 'var<storage,read_write>';

export async function connect() {
  if (!navigator.gpu) throw Error('This browser has no WebGPU.');
  const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!ad) throw Error('No graphics chip is available to this browser.');
  const L = ad.limits, d = await ad.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize } });
  return d;
}

export class Solver {
  // basis: set for a material with a direction. Every cube then has its own stiffness matrix, built from its 36 numbers C (setC).
  constructor(d, shapes, KE, G, free, basis) {
    this.full = !!basis; if (basis) { this.basis = null; this.bs = basis; }
    this.d = d; this.L = shapes.length - 1; this.shapes = shapes; this.pipes = new Map();
    const M = shapes.map(s => (s[0] + 1) * (s[1] + 1) * (s[2] + 1)), ne = shapes.map(s => s[0] * s[1] * s[2]);
    this.M = M; this.ne = ne; this.n = 3 * M[this.L];
    const S = 16;
    this.KE = this.buf(KE); this.G = this.buf(G); this.free = this.buf(free); this.E = this.buf(ne[0] * 4);
    this.zero = this.buf(3 * Math.max(...M) * S);
    this.lv = shapes.map((s, l) => ({
      u: d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), p: new ArrayBuffer(48),
      x: this.buf(3 * M[l] * S), r: this.buf(3 * M[l] * S), t: l < this.L ? this.buf(3 * M[l] * S) : null, D: this.buf(3 * M[l] * 4), K: l || this.full ? this.buf(ne[l] * 2304) : null }));
    if (this.full) { this.basis = this.buf(this.bs); this.C = this.buf(ne[0] * 144); }
    this.lv.forEach((v, l) => { new Int32Array(v.p).set([...shapes[l], M[l], ...(shapes[l + 1] || [1, 1, 1]), M[l + 1] || 1]); });
    for (const k of ['X', 'P', 'AP', 'old', 'F']) this[k] = this.buf(3 * M[0] * S);
    this.part = this.buf(2 * Math.ceil(3 * M[0] / 1024) * S); this.sc = this.buf(8 * S); this.en = this.buf(ne[0] * 4); this.W = this.buf(S);
    this.read = d.createBuffer({ size: Math.max(3 * M[0] * S, ne[this.L] * 2304), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.first = true; this.eig = shapes.slice(0, this.L).map((_, l) => this.buf(3 * M[l] * S));
  }
  buf(a) {
    const b = this.d.createBuffer({ size: typeof a === 'number' ? a : a.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (typeof a !== 'number') this.d.queue.writeBuffer(b, 0, a);
    return b;
  }
  destroy() { for (const v of Object.values(this)) if (v instanceof GPUBuffer) v.destroy(); for (const v of this.lv) for (const b of Object.values(v)) if (b instanceof GPUBuffer) b.destroy(); for (const b of [...this.eig, ...(this.A || [])]) b.destroy(); }
  // code is WGSL with $names for buffers; use: {name: [access type, buffer]}
  op(code, use, count, u, size = 64) {
    const names = Object.keys(use), dec = names.map((n, i) => `@group(0)@binding(${i + 1})${use[n][0]};`).join('\n');
    const src = HEAD + dec + '\n' + code; let p = this.pipes.get(src);
    if (!p) { p = this.d.createComputePipeline({ layout: 'auto', compute: { module: this.d.createShaderModule({ code: src }), entryPoint: 'main' } }); this.pipes.set(src, p); }
    const bg = this.d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: u } }, ...names.map((n, i) => ({ binding: i + 1, resource: { buffer: use[n][1] } }))] });
    const g = Math.ceil(count / size), y = Math.ceil(g / 65535), x = Math.ceil(g / y);
    return e => { e.setPipeline(p); e.setBindGroup(0, bg); e.dispatchWorkgroups(x, y); };
  }
  MAIN(s = 64) { return `@compute @workgroup_size(${s}) fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) li:u32,@builtin(num_workgroups) nw:vec3u){let id=i32((wg.y*nw.x+wg.x)*${s}u+li);`; }
  build() {
    const v4 = 'array<vec4f>', f = 'array<f32>', V = this.lv, me = this;
    // A x at one node, for level l
    const own = l => l || me.full;                       // cubes of this level have their own matrix
    const Ax = l => own(l) ? `fn Ax(p:vec3i)->mat3x4f{var o=mat3x4f();let M=q.N.w;for(var c=0;c<8;c++){let e=p-co(c);if(any(e<vec3i(0))||any(e>=q.N.xyz)){continue;}let b=el(e)*576+c*72;
for(var a=0;a<8;a++){let n=nd(e+co(a));let u0=x[n];let u1=x[n+M];let u2=x[n+2*M];for(var i=0;i<3;i++){let k=b+i*24+3*a;o[i]+=K[k]*u0+K[k+1]*u1+K[k+2]*u2;}}}return o;}`
      : `fn Ax(p:vec3i)->mat3x4f{var o=mat3x4f();let M=q.N.w;for(var c=0;c<8;c++){let e=p-co(c);if(any(e<vec3i(0))||any(e>=q.N.xyz)){continue;}let m=E[el(e)];if(m==0){continue;}var s=mat3x4f();
for(var a=0;a<8;a++){let n=nd(e+co(a));let u0=x[n];let u1=x[n+M];let u2=x[n+2*M];for(var i=0;i<3;i++){let k=c*72+i*24+3*a;s[i]+=K[k]*u0+K[k+1]*u1+K[k+2]*u2;}}o+=m*s;}return o;}`;
    const A = (l, x) => l ? { K: [`${RO} K:${f}`, V[l].K], x: [`${RO} x:${v4}`, x] } : { K: [`${RO} K:${f}`, me.full ? V[0].K : me.KE], ...(me.full ? {} : { E: [`${RO} E:${f}`, me.E] }), fr: [`${RO} fr:${f}`, me.free], x: [`${RO} x:${v4}`, x] };
    const mask = l => l ? '' : '*fr[j]';
    // t = r - A x
    const resid = (l, x, r, t) => me.op(Ax(l) + me.MAIN() + `let M=q.N.w;if(id>=M){return;}let o=Ax(at(id));for(var i=0;i<3;i++){let j=id+i*M;t[j]=r[j]-o[i]${mask(l)};}}`, { ...A(l, x), r: [`${RO} r:${v4}`, r], t: [`${RW} t:${v4}`, t] }, me.M[l], V[l].u);
    const smooth = (l, w, add) => me.op(me.MAIN() + `if(id>=3*q.N.w){return;}x[id]=${add ? 'x[id]+' : ''}q.w.${w}*D[id]*t[id];}`, { x: [`${RW} x:${v4}`, V[l].x], D: [`${RO} D:${f}`, V[l].D], t: [`${RO} t:${v4}`, add ? V[l].t : V[l].r] }, 3 * me.M[l], V[l].u);
    const restrict = l => me.op(me.MAIN() + `let Mc=q.C.w;if(id>=Mc){return;}let a=q.C.z+1;let b=q.C.y+1;let p=2*vec3i(id/(a*b),(id/a)%b,id%a);var o=mat3x4f();
for(var i=-1;i<2;i++){for(var j=-1;j<2;j++){for(var k=-1;k<2;k++){let g=p+vec3i(i,j,k);if(any(g<vec3i(0))||any(g>q.N.xyz)){continue;}let w=1./f32(1<<u32(abs(i)+abs(j)+abs(k)));let n=nd(g);for(var c=0;c<3;c++){o[c]+=w*t[n+c*q.N.w];}}}}
for(var c=0;c<3;c++){r[id+c*Mc]=o[c];}}`, { t: [`${RO} t:${v4}`, V[l].t], r: [`${RW} r:${v4}`, V[l + 1].r] }, me.M[l + 1], V[l].u);
    const prolong = l => me.op(me.MAIN() + `let M=q.N.w;if(id>=M){return;}let p=at(id);let h=p>>vec3u(1);let o=p&vec3i(1);var s=mat3x4f();
for(var i=0;i<=o.x;i++){for(var j=0;j<=o.y;j++){for(var k=0;k<=o.z;k++){let n=nc(h+vec3i(i,j,k));for(var c=0;c<3;c++){s[c]+=e[n+c*q.C.w];}}}}let w=1./f32(1<<u32(o.x+o.y+o.z));
for(var c=0;c<3;c++){let j=id+c*M;x[j]+=w*s[c]${mask(l)};}}`, { e: [`${RO} e:${v4}`, V[l + 1].x], x: [`${RW} x:${v4}`, V[l].x], ...(l ? {} : { fr: [`${RO} fr:${f}`, me.free] }) }, me.M[l], V[l].u);
    this.cyc = [];
    const down = [], up = [];
    for (let l = 0; l < this.L; l++) {
      const R = resid(l, V[l].x, V[l].r, V[l].t);
      down.push(smooth(l, 'x', 0), R, smooth(l, 'y', 1), R, restrict(l));
      up.unshift(prolong(l), R, smooth(l, 'y', 1), R, smooth(l, 'x', 1));
    }
    const n = this.n; this.A = [this.buf(n * n * 4), this.buf(n * n * 4)]; this.S = this.buf(n * 4);
    const cu = this.lv[this.L].u;
    this.coarse = this.op(this.MAIN() + `let n=3*q.N.w;if(id>=n){return;}var o=vec4f(0);for(var j=0;j<n;j++){o+=A[id*n+j]*S[j]*r[j];}x[id]=S[id]*o;}`, { A: [`${RO} A:${f}`, this.A[n % 2]], S: [`${RO} S:${f}`, this.S], r: [`${RO} r:${v4}`, V[this.L].r], x: [`${RW} x:${v4}`, V[this.L].x] }, n, cu);
    this.cyc = [...down, this.coarse, ...up];
    // stiffness of the coarser grids and the smoothers' diagonals
    this.mk = [];
    if (this.full) this.mk.push(this.op(this.MAIN() + `let ne=q.N.x*q.N.y*q.N.z*576;if(id>=ne){return;}let e=id/576;let k=id%576;let M=q.N.w;let p=vec3i(e/(q.N.y*q.N.z),(e/q.N.z)%q.N.y,e%q.N.z);let i=k/24;let j=k%24;
var s=0.;for(var a=0;a<36;a++){s+=C[e*36+a]*B[a*576+k];}K[id]=s*fr[nd(p+co(i/3))+(i%3)*M]*fr[nd(p+co(j/3))+(j%3)*M];}`,
      { C: [`${RO} C:${f}`, this.C], B: [`${RO} B:${f}`, this.basis], fr: [`${RO} fr:${f}`, this.free], K: [`${RW} K:${f}`, V[0].K] }, this.ne[0] * 576, V[0].u));
    else this.mk.push(this.op(this.MAIN() + `let ne=q.N.x*q.N.y*q.N.z*576;if(id>=ne){return;}let e=id/576;let k=id%576;let p=vec3i(e/(q.N.y*q.N.z),(e/q.N.z)%q.N.y,e%q.N.z);let f=2*q.N.xyz;var s=0.;
for(var c=0;c<8;c++){let g=2*p+co(c);s+=E[(g.x*f.y+g.y)*f.z+g.z]*G[c*576+k];}K[id]=s;}`, { E: [`${RO} E:${f}`, this.E], G: [`${RO} G:${f}`, this.G], K: [`${RW} K:${f}`, V[1].K] }, this.ne[1] * 576, V[1].u));
    if (this.bc) this.mk.push(this.op(this.MAIN() + `let n=i32(arrayLength(&I))/3;if(id>=n*576){return;}let g=id/576;let k=id%576;var s=0.;for(var i=I[3*g+1];i<I[3*g+2];i++){s+=E[J[i]]*B[i*576+k];}K[I[3*g]*576+k]+=s;_=q.w.x;}`,
      { I: [`${RO} I:array<i32>`, this.bc.I], J: [`${RO} J:array<i32>`, this.bc.J], B: [`${RO} B:${f}`, this.bc.B], E: [`${RO} E:${f}`, this.E], K: [`${RW} K:${f}`, V[1].K] }, this.bc.n * 576, V[1].u));
    for (let l = this.full ? 1 : 2; l <= this.L; l++) this.mk.push(this.op(`fn sh(c:vec3i,p:vec3i,a:vec3i)->f32{let x=vec3f(c+p)*.5;let w=select(1.-x,x,a==vec3i(1));return w.x*w.y*w.z;}
var<private> T:array<f32,576>;` + this.MAIN(1) + `let nx=q.N;if(id>=nx.x*nx.y*nx.z){return;}let p=vec3i(id/(nx.y*nx.z),(id/nx.z)%nx.y,id%nx.z);let f=2*nx.xyz;var o:array<f32,576>;
for(var c=0;c<8;c++){let cc=co(c);let g=2*p+cc;let b=((g.x*f.y+g.y)*f.z+g.z)*576;
for(var r=0;r<24;r++){for(var a=0;a<8;a++){var s=vec3f(0);for(var m=0;m<8;m++){let w=sh(cc,co(m),co(a));if(w==0){continue;}let k=b+r*24+3*m;s+=w*vec3f(F[k],F[k+1],F[k+2]);}T[r*24+3*a]=s.x;T[r*24+3*a+1]=s.y;T[r*24+3*a+2]=s.z;}}
for(var a=0;a<8;a++){for(var m=0;m<8;m++){let w=sh(cc,co(m),co(a));if(w==0){continue;}for(var i=0;i<3;i++){for(var j=0;j<24;j++){o[(3*a+i)*24+j]+=w*T[(3*m+i)*24+j];}}}}}
for(var k=0;k<576;k++){K[id*576+k]=o[k];}}`, { F: [`${RO} F:${f}`, V[l - 1].K], K: [`${RW} K:${f}`, V[l].K] }, this.ne[l], V[l].u, 1));
    for (let l = 0; l < this.L; l++) this.mk.push(this.op(this.MAIN() + `let M=q.N.w;if(id>=M){return;}let p=at(id);var d=vec3f(0);for(var c=0;c<8;c++){let e=p-co(c);if(any(e<vec3i(0))||any(e>=q.N.xyz)){continue;}
let b=${own(l) ? 'el(e)*576+' : ''}c*75;d+=${own(l) ? '' : 'E[el(e)]*'}vec3f(K[b],K[b+25],K[b+50]);}for(var i=0;i<3;i++){let j=id+i*M;let v=d[i]${mask(l)};D[j]=select(0.,1./v,v>q.w.z);}}`,
      { K: [`${RO} K:${f}`, own(l) ? V[l].K : this.KE], ...(l ? {} : { ...(this.full ? {} : { E: [`${RO} E:${f}`, this.E] }), fr: [`${RO} fr:${f}`, this.free] }), D: [`${RW} D:${f}`, V[l].D] }, this.M[l], V[l].u));
    // largest eigenvalue of D A, by repeated application
    this.pow = [];
    for (let l = 0; l < this.L; l++) this.pow.push([resid(l, V[l].x, this.zero, V[l].t), this.op(this.MAIN() + `if(id>=3*q.N.w){return;}x[id]=-D[id]*t[id];}`, { x: [`${RW} x:${v4}`, V[l].x], D: [`${RO} D:${f}`, V[l].D], t: [`${RO} t:${v4}`, V[l].t] }, 3 * this.M[l], V[l].u)]);
    // dot products: slot 0 = a.b, slot 1 = c.b
    const u0 = V[0].u, n0 = 3 * this.M[0], wg = Math.ceil(n0 / 1024);
    this.dots = (a, b, c, slot, cnt = n0, u = u0) => [this.op(`var<workgroup> s:array<mat2x4f,64>;@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) li:u32){let n=3*q.N.w;var o=mat2x4f();
for(var i=0;i<16;i++){let j=i32(wg.x)*1024+i32(li)*16+i;if(j<n){o[0]+=a[j]*b[j];${c ? 'o[1]+=c[j]*b[j];' : ''}}}s[li]=o;workgroupBarrier();if(li==0){for(var i=1;i<64;i++){o+=s[i];}p[2*wg.x]=o[0];p[2*wg.x+1]=o[1];}}`.replace('a[j]*b[j]', a === b ? 'b[j]*b[j]' : 'a[j]*b[j]'),
      { ...(a === b ? {} : { a: [`${RO} a:${v4}`, a] }), b: [`${RO} b:${v4}`, b], ...(c ? { c: [`${RO} c:${v4}`, c] } : {}), p: [`${RW} p:${v4}`, this.part] }, cnt, u, 1024),
    this.op(`@compute @workgroup_size(1) fn main(){let n=(3*q.N.w+1023)/1024;var o=mat2x4f();for(var i=0;i<n;i++){o[0]+=p[2*i];o[1]+=p[2*i+1];}s[${slot}]=o[0];${c ? `s[${slot + 1}]=o[1];` : ''}}`, { p: [`${RO} p:${v4}`, this.part], s: [`${RW} s:${v4}`, this.sc] }, 1, u, 1)];
    this.grow = V.slice(0, this.L).map((v, l) => { const c = 3 * this.M[l], e = this.eig[l], f1 = { x: [`${RW} x:${v4}`, v.x], e: [`${RO} e:${v4}`, e] };
      return [this.op(this.MAIN() + `if(id>=3*q.N.w){return;}x[id]=e[id];}`, f1, c, v.u), this.dots(v.x, v.x, null, 6, c, v.u), this.dots(v.x, v.x, null, 7, c, v.u),
        this.op(this.MAIN() + `if(id>=3*q.N.w){return;}e[id]=x[id]/sqrt(dot(s[7],vec4f(1)));}`, { x: [`${RO} x:${v4}`, v.x], e: [`${RW} e:${v4}`, e], s: [`${RO} s:${v4}`, this.sc] }, c, v.u)]; });
    // conjugate gradients. scalars: 0 r.z, 1 old r.z, 2 p.Ap, 4 r.r, 5 previous r.z
    const R = V[0].r, Z = V[0].x, div = 'fn dv(a:vec4f,b:vec4f)->vec4f{return select(vec4f(0),a/b,b>vec4f(1e-37));}\n';
    this.it = [...this.cyc, ...this.dots(R, Z, this.old, 0),
      this.op(div + this.MAIN() + `if(id>=3*q.N.w){return;}P[id]=z[id]+dv(s[0]-s[1],s[5])*P[id];}`, { s: [`${RO} s:${v4}`, this.sc], z: [`${RO} z:${v4}`, Z], P: [`${RW} P:${v4}`, this.P] }, n0, u0),
      resid(0, this.P, this.zero, this.AP), ...this.dots(this.P, this.AP, null, 2),
      this.op(div + this.MAIN() + `if(id>=3*q.N.w){return;}let a=dv(s[0],-s[2]);X[id]+=a*P[id];o[id]=r[id];r[id]+=a*y[id];}`, { s: [`${RO} s:${v4}`, this.sc], P: [`${RO} P:${v4}`, this.P], y: [`${RO} y:${v4}`, this.AP], X: [`${RW} X:${v4}`, this.X], o: [`${RW} o:${v4}`, this.old], r: [`${RW} r:${v4}`, R] }, n0, u0),
      this.op(`@compute @workgroup_size(1) fn main(){s[5]=s[0]*min(q.w.w,1.);}`, { s: [`${RW} s:${v4}`, this.sc] }, 1, u0, 1)];
    this.rr = this.dots(R, R, null, 4);
    this.begin = [resid(0, this.X, this.F, R)];
    this.energy = this.op(this.MAIN() + `let N=q.N.xyz;if(id>=N.x*N.y*N.z){return;}let e=vec3i(id/(N.y*N.z),(id/N.z)%N.y,id%N.z);var u:array<vec4f,24>;for(var a=0;a<8;a++){let n=nd(e+co(a));for(var i=0;i<3;i++){u[3*a+i]=x[n+i*q.N.w];}}
var s=vec4f(0);for(var i=0;i<24;i++){var y=vec4f(0);for(var j=0;j<24;j++){y+=K[i*24+j]*u[j];}s+=y*u[i];}o[id]=dot(s,W[0]);}`, { x: [`${RO} x:${v4}`, this.X], K: [`${RO} K:${f}`, this.KE], W: [`${RO} W:${v4}`, this.W], o: [`${RW} o:${f}`, this.en] }, this.ne[0], u0);
    // Gauss-Jordan inverse of the coarsest grid
    const d = this.d, al = 256; this.piv = d.createBuffer({ size: al * n, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const pv = new Int32Array(64 * n); for (let k = 0; k < n; k++) { pv[64 * k] = k; pv[64 * k + 1] = n; } d.queue.writeBuffer(this.piv, 0, pv);
    const lay = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }, { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } }, { binding: 2, visibility: 4, buffer: { type: 'storage' } }] });
    this.gj = d.createComputePipeline({ layout: d.createPipelineLayout({ bindGroupLayouts: [lay] }), compute: { entryPoint: 'main', module: d.createShaderModule({ code: `@group(0)@binding(0)var<uniform> k:vec4i;@group(0)@binding(1)var<storage,read> a:array<f32>;@group(0)@binding(2)var<storage,read_write> b:array<f32>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u){let n=k.y;let i=i32(g.y);let j=i32(g.x);if(i>=n||j>=n){return;}let p=1./a[k.x*n+k.x];var v:f32;
if(i==k.x){v=select(a[i*n+j]*p,p,j==k.x);}else if(j==k.x){v=-a[i*n+j]*p;}else{v=a[i*n+j]-a[i*n+k.x]*a[k.x*n+j]*p;}b[i*n+j]=v;}` }) } });
    this.gjb = [0, 1].map(s => d.createBindGroup({ layout: lay, entries: [{ binding: 0, resource: { buffer: this.piv, size: 16 } }, { binding: 1, resource: { buffer: this.A[s] } }, { binding: 2, resource: { buffer: this.A[1 - s] } }] }));
  }
  setBC(I, J, B) { this.bc = I.length ? { n: I.length / 3, I: this.buf(I), J: this.buf(J), B: this.buf(B) } : null; }
  run(ops, times = 1) { const c = this.d.createCommandEncoder(), p = c.beginComputePass(); for (let i = 0; i < times; i++) for (const o of ops) o(p); p.end(); this.d.queue.submit([c.finish()]); }
  async get(b, bytes) {
    const c = this.d.createCommandEncoder(); c.copyBufferToBuffer(b, 0, this.read, 0, bytes); this.d.queue.submit([c.finish()]);
    await this.read.mapAsync(GPUMapMode.READ, 0, bytes); const a = new Float32Array(this.read.getMappedRange(0, bytes).slice(0)); this.read.unmap(); return a;
  }
  uni(l, w) { new Float32Array(this.lv[l].p, 32, 4).set(w); this.d.queue.writeBuffer(this.lv[l].u, 0, this.lv[l].p); }
  async setE(E, tiny, careful = false) {
    const q = this.d.queue; q.writeBuffer(this.full ? this.C : this.E, 0, E); this.tiny = tiny;
    if (this.first) { this.lv.forEach((_, l) => this.uni(l, [0, 0, tiny, 1])); this.build(); }
    this.run(this.mk);
    const fresh = this.first || careful; if (careful) this.ridge = 1e-4;   // see ridge in fem.py
    // the smoother's safe step follows the design: a value that is too low makes the solver diverge
    if (fresh) {
      this.lam = [];
      for (let l = 0; l < this.L; l++) {
        const v = new Float32Array(12 * this.M[l]); let s = 1; for (let i = 0; i < v.length; i++) { s = (s * 16807) % 2147483647; v[i] = s / 1073741823 - 1; }
        q.writeBuffer(this.eig[l], 0, v);
      }
    }
    for (let l = 0; l < this.L; l++) {
      for (let i = 0; careful && i < 6; i++) this.run([this.grow[l][0], ...Array(7).fill(this.pow[l]).flat(), ...this.grow[l][1], ...this.pow[l], ...this.grow[l][2], this.grow[l][3]]);   // rescaled each time: 32-bit numbers overflow
      this.run([this.grow[l][0], ...Array(fresh ? 11 : 5).fill(this.pow[l]).flat(), ...this.grow[l][1], ...this.pow[l], ...this.grow[l][2], this.grow[l][3]]);
      const a = await this.get(this.sc, 128); let u = 0, w = 0; for (let i = 0; i < 4; i++) { u += a[24 + i]; w += a[28 + i]; }
      const lam = this.lam[l] = 1.15 * Math.sqrt(w / u), th = lam * 7 / 12, de = lam * 5 / 12;
      this.uni(l, [1 / (th + de * Math.cos(Math.PI / 4)), 1 / (th + de * Math.cos(3 * Math.PI / 4)), tiny, 1]);
    }
    this.first = false;
    // coarsest grid: assemble here, invert on the chip (scaled so that single precision is enough)
    const n = this.n, M = n / 3, [nx, ny, nz] = this.shapes[this.L], K = await this.get(this.lv[this.L].K, this.ne[this.L] * 2304), A = new Float64Array(n * n), id = new Int32Array(24);
    for (let e = 0; e < this.ne[this.L]; e++) {
      const x = Math.floor(e / (ny * nz)), y = Math.floor(e / nz) % ny, z = e % nz;
      for (let c = 0; c < 8; c++) for (let i = 0; i < 3; i++) id[3 * c + i] = ((x + (c >> 2)) * (ny + 1) + y + (c >> 1 & 1)) * (nz + 1) + z + (c & 1) + i * M;
      for (let i = 0; i < 24; i++) for (let j = 0; j < 24; j++) A[id[i] * n + id[j]] += K[e * 576 + i * 24 + j];
    }
    let top = 0; for (let i = 0; i < n; i++) top = Math.max(top, A[i * n + i]);
    const s = new Float32Array(n); for (let i = 0; i < n; i++) s[i] = A[i * n + i] > 1e-9 * top ? 1 / Math.sqrt(A[i * n + i]) : 0;
    const B = new Float32Array(n * n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) B[i * n + j] = i === j ? 1 + (this.ridge || 2e-6) : A[i * n + j] * s[i] * s[j];
    this.lastS = s; q.writeBuffer(this.S, 0, s); q.writeBuffer(this.A[0], 0, B);
    const c = this.d.createCommandEncoder(), p = c.beginComputePass(); p.setPipeline(this.gj); const g = Math.ceil(n / 8);
    for (let k = 0; k < n; k++) { p.setBindGroup(0, this.gjb[k % 2], [256 * k]); p.dispatchWorkgroups(g, g); }
    p.end(); q.submit([c.finish()]);
  }
  async dump() { const c = this.d.createCommandEncoder(), b = this.d.createBuffer({ size: this.n * this.n * 4, usage: 9 }); c.copyBufferToBuffer(this.A[this.n % 2], 0, b, 0, b.size); this.d.queue.submit([c.finish()]); await b.mapAsync(1); return new Float32Array(b.getMappedRange().slice(0)); }
  // F, X0: four loads side by side, already divided by the size of each load. Returns [solutions, steps, remaining error per load].
  async solve(F, X0, tol, itmax) {
    const q = this.d.queue; q.writeBuffer(this.F, 0, F); q.writeBuffer(this.X, 0, X0 || new Float32Array(F.length));
    let its = 0, e = [1, 1, 1, 1], last = 1e9;
    for (let round = 0; round < 4; round++) {            // each round restarts from the true error
      this.run(this.begin); q.writeBuffer(this.sc, 0, new Float32Array(32));
      const err = async () => { this.run(this.rr); return Array.from(await this.get(this.sc, 128)).slice(16, 20).map(Math.sqrt); };
      e = await err(); let m = Math.max(...e); if (!(m > tol) || m > 0.5 * last) break; last = m;
      while (m > 0.7 * tol && its < itmax) { this.run(this.it, 4); its += 4; const w = Math.max(...(e = await err())); if (!isFinite(w)) throw Error('solver diverged'); if (its > 40 && w > 0.98 * m) { m = w; break; } m = w; }
    }
    return [await this.get(this.X, 48 * this.M[0]), its, e];
  }
  async energies(w) { this.d.queue.writeBuffer(this.W, 0, new Float32Array(w)); this.run([this.energy]); return this.get(this.en, 4 * this.ne[0]); }
}

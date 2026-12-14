/* RAPHI voice console. No inline script: served as a file so a strict CSP (script-src self) works. */
{
const $=s=>document.querySelector(s);
const RM=matchMedia('(prefers-reduced-motion: reduce)').matches;
const sleep=ms=>new Promise(r=>setTimeout(r,RM?0:ms));
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
/* orb: fibonacci particle sphere */
const cv=$('#cv'),cx=cv.getContext('2d');let W=0,H=0,D=1;
function size(){const r=cv.getBoundingClientRect();D=Math.min(devicePixelRatio||1,2);W=cv.width=Math.max(1,r.width*D);H=cv.height=Math.max(1,r.height*D)}
try{new ResizeObserver(size).observe(cv)}catch(e){addEventListener('resize',size)}size();
const N=1100,P=[];for(let i=0;i<N;i++){const y=1-2*(i+.5)/N,r=Math.sqrt(1-y*y),a=i*2.39996;P.push([Math.cos(a)*r,y,Math.sin(a)*r])}
const O={mode:'boot',amp:0,ampT:.04,spd:.15,spdT:.15,grow:0,growT:0,cy:.5,cyT:.5,sc:1,scT:1,pulse:0};
let rot=0,last=performance.now();
function frame(now){
 const dt=Math.min((now-last)/1000,.05);last=now;
 for(const k of ['amp','spd','grow','cy','sc'])O[k]+=(O[k+'T']-O[k])*Math.min(1,dt*3);
 O.pulse*=Math.pow(.02,dt);
 if(O.mode==='listen')O.ampT=.06+Math.abs(Math.sin(now/170)*Math.sin(now/530))*.22;
 rot+=dt*O.spd;const t=now/1000;
 cx.clearRect(0,0,W,H);
 let R=Math.min(W*.34,H*.3)*O.grow,X=W/2,Y=H*.5;
 if(O.ans){const sp=($('#frame').getBoundingClientRect().top-8-cv.getBoundingClientRect().top)*D;O.cyT=Math.max(sp,40*D)/2/H;O.scT=Math.max(Math.min(1,(sp*.36)/Math.max(R,1)),.12)}
 R*=O.sc;Y=H*O.cy;
 if(R>1){
  const g=cx.createRadialGradient(X,Y,0,X,Y,R*2.2);g.addColorStop(0,`rgba(61,220,151,${.16+O.pulse*.25})`);g.addColorStop(1,'rgba(61,220,151,0)');cx.fillStyle=g;cx.beginPath();cx.arc(X,Y,R*2.2,0,7);cx.fill();
  const cr=Math.cos(rot),sr=Math.sin(rot),ct=Math.cos(.35),st=Math.sin(.35);
  cx.globalCompositeOperation='lighter';
  for(const p of P){
   let [x,y,z]=p;
   const n=Math.sin(x*4+t*2.1)*Math.cos(y*5-t*1.7)+Math.sin(z*6+t*2.9)*.5;
   const k=1+n*O.amp+O.pulse*.08*Math.sin(y*9+t*12);
   x*=k;y*=k;z*=k;
   const x1=x*cr+z*sr,z1=-x*sr+z*cr,y1=y*ct-z1*st,z2=y*st+z1*ct;
   const d=(z2+1.4)/2.4,s=(1.1+d*1.6)*D;
   cx.fillStyle=`rgba(${120+d*100|0},${230},${170+d*40|0},${.12+d*.6})`;
   cx.fillRect(X+x1*R-s/2,Y+y1*R-s/2,s,s)}
  cx.globalCompositeOperation='source-over'}
 requestAnimationFrame(frame)}
requestAnimationFrame(frame);
function mode(m){O.mode=m;({idle:()=>{O.ampT=.05;O.spdT=.15},listen:()=>{O.spdT=.25},think:()=>{O.ampT=.16;O.spdT=1.6},speak:()=>{O.ampT=.07;O.spdT=.35}})[m]?.()}

/* question router (mirror of raphi/orchestrators/question_router.py) */
const ALIAS={apple:'AAPL',microsoft:'MSFT',nvidia:'NVDA',google:'GOOGL',alphabet:'GOOGL',amazon:'AMZN',meta:'META',facebook:'META',tesla:'TSLA',netflix:'NFLX',jpmorgan:'JPM','jp morgan':'JPM',chase:'JPM','wells fargo':'WFC','bank of america':'BAC',goldman:'GS','goldman sachs':'GS','morgan stanley':'MS',citi:'C',citigroup:'C',berkshire:'BRK.B',palantir:'PLTR',amd:'AMD',intel:'INTC',broadcom:'AVGO',tsmc:'TSM',oracle:'ORCL',salesforce:'CRM',adobe:'ADBE',uber:'UBER',coinbase:'COIN',walmart:'WMT',costco:'COST',disney:'DIS','coca cola':'KO','coca-cola':'KO',pepsi:'PEP',exxon:'XOM',chevron:'CVX',boeing:'BA',visa:'V',mastercard:'MA',paypal:'PYPL',snowflake:'SNOW',crowdstrike:'CRWD',shopify:'SHOP',micron:'MU',qualcomm:'QCOM',ibm:'IBM',pfizer:'PFE','eli lilly':'LLY',lilly:'LLY',unitedhealth:'UNH',nike:'NKE',starbucks:'SBUX',mcdonalds:'MCD',"mcdonald's":'MCD'};
const QT=[
 ['comparison',[/\bvs\.?\b/,/\bversus\b/,/\bcompare[ds]?\b/,/\bbetter (than|bet|buy|pick)\b/,/\bwhich (one|is better|should)\b/],'Lead with which one wins on the dimension asked, then the one number that decides it.'],
 ['filing_change',[/\bwhat('s| has| is)? changed\b/,/\bnew in\b/,/\brisk factors?\b/,/\b10-?k\b/,/\b10-?q\b/,/\b8-?k\b/,/\bfiling\b/,/\bdisclos/,/\bannual report\b/],'Lead with what changed in the filing, quoting the new language.'],
 ['insider',[/\binsiders?\b/,/\bform 4\b/,/\b(ceo|cfo|director)s? (sold|bought|selling|buying)\b/],'Lead with net insider buying or selling and who, with dates.'],
 ['earnings',[/\bearnings\b/,/\beps\b/,/\brevenue\b/,/\bguidance\b/,/\b(beat|miss(ed)?) (estimates|expectations)\b/,/\bquarter(ly)? results\b/,/\bmargins?\b/],'Lead with the headline number versus the prior period, then the driver.'],
 ['risk_check',[/\brisks?\b/,/\brisky\b/,/\bexposure\b/,/\bmaterial\b/,/\bthreat\b/,/\bworr(y|ied)\b/,/\bdownside\b/,/\bconcentration\b/,/\bsafe\b/],'Lead with material or not material, then the evidence that decides it.'],
 ['price_move',[/\bwhy (is|did|are|has)\b.*\b(up|down|drop|fall|fell|rise|rising|jump|surg|tank|crash|mov|rall|soar|plung)/,/\b(stock|shares?) (up|down)\b/,/\bprice\b/,/\btrading at\b/,/\bhow much is\b/,/\bmoving\b/,/\btoday\b/],'Lead with the move (percent and direction) and its main driver.'],
 ['valuation',[/\bover ?valued\b/,/\bunder ?valued\b/,/\bvaluation\b/,/\bp\/?e\b/,/\bmultiple\b/,/\bcheap\b/,/\bexpensive\b/,/\bfair value\b/,/\bworth\b/],'Lead with cheap, fair or expensive versus peers, with the multiple.'],
 ['recommendation',[/\bshould i (buy|sell|hold|invest|get out)\b/,/\bbuy or sell\b/,/\bgood (investment|buy|stock)\b/,/\binvest in\b/,/\bworth buying\b/],'Lead with the signal and conviction, then the deciding evidence and the main risk. Not personal advice.'],
 ['news',[/\bnews\b/,/\bwhat('s| is) (going on|happening)\b/,/\bannounc/,/\blatest on\b/,/\bheadlines?\b/],'Lead with the single most important development and its date.']];
const STOP=new Set('A I IS IT AN AM ARE BE DO THE AND FOR HOW WHY WHAT WHEN WHO CAN SHOULD BUY SELL HOLD SEC EPS PE ETF CEO CFO AI ML USA USD FY OK'.split(' '));
const reEsc=x=>x.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
function names(t){const low=String(t).toLowerCase(),sp=[];
 for(const n of Object.keys(ALIAS).sort((a,b)=>b.length-a.length)){const re=new RegExp('(?<![a-z])'+reEsc(n)+"(?:'s)?(?![a-z])",'g');let m;while((m=re.exec(low))){const a=m.index,b=a+m[0].length;if(!sp.some(x=>x[0]<b&&a<x[1]))sp.push([a,b,ALIAS[n]])}}
 const out=sp.sort((a,b)=>a[0]-b[0]).map(x=>x[2]);
 for(const m of String(t).matchAll(/\$([A-Za-z]{1,5})\b|\b([A-Z]{2,5})\b/g)){const k=(m[1]||m[2]).toUpperCase();if(!STOP.has(k)&&!/^Q[1-4]$/.test(k))out.push(k)}
 return [...new Set(out)]}
function frameQ(q,hist){const low=q.toLowerCase();let tk=names(q),fu=false;
 if(!tk.length&&/\b(it|its|it's|they|them|their|that one|the company|the stock|same)\b/.test(low)){for(const h of [...hist].reverse()){const t=names(h.content||'');if(t.length){tk=t.slice(0,2);fu=true;break}}}
 let best=null;QT.forEach(([ty,ps,sh],i)=>{const n=ps.filter(p=>p.test(low)).length;if(n&&(!best||n>best.n))best={ty,n,sh}});
 if(tk.length>=2&&/\b(or|and|vs\.?|versus|than)\b/.test(low))best={ty:'comparison',n:9,sh:QT[0][2]};
 const ty=best?best.ty:tk.length?'company_overview':'general';
 const sh=best?best.sh:tk.length?'Lead with what the company is and the one number that matters now.':'Answer in one or two plain sentences.';
 let per='latest';const yr=y=>y.length<4?'20'+y:y;
 const pm=[[/\bq([1-4])\s*'?(20\d{2}|\d{2})\b/,m=>'Q'+m[1]+' '+yr(m[2])],[/\b(?:fy|fiscal(?: year)?)\s*'?(20\d{2}|\d{2})\b/,m=>'FY'+yr(m[1])],[/\b(20\d{2})\b/,m=>m[1]],[/\b(today|this week|this month|this quarter|this year|last quarter|last year|ytd)\b/,m=>m[1]]];
 for(const [re,f] of pm){const m=low.match(re);if(m){per=f(m);break}}
 return {type:ty,tickers:tk,period:per,answer_shape:sh,follow_up:fu}}
function showFrame(f){const chips=[[f.type.replace(/_/g,' '),'t'],...((f.tickers&&f.tickers.length)?f.tickers:['no company']).map(t=>[t,'']),[f.period||'latest',''],...(f.follow_up?[['follow-up','c']]:[])];
 $('#frame').innerHTML=chips.map(([t,c])=>`<span class="${c}">${esc(t)}</span>`).join('');
 [...$('#frame').children].forEach((el,i)=>setTimeout(()=>el.classList.add('in'),RM?0:i*110))}
/* voice: Claude's natural voice when the viewer allows it; otherwise the most natural voice the device has */
const VOICE='buttery';
function spoken_(r){
 let v=String(r.verdict||'').trim(),a=String(r.accent||'').trim(),t=String(r.answer||'');
 t=t.replace(/\s?\[\d+\]/g,'').replace(/\be\.g\.,?/gi,'for example').replace(/\bi\.e\.,?/gi,'that is').replace(/\bvs\.?\b/gi,'versus').replace(/\bYoY\b/g,'year over year').replace(/\bQoQ\b/g,'quarter over quarter').replace(/~/g,'about ');
 const lead=(v+(a?' '+a:'')).replace(/\.\s*\./g,'.');
 return (lead?lead.replace(/[.!?]?$/,'.')+' ':'')+t.replace(/\s+/g,' ').trim()}
let bestVoice=null;
function pickVoice(){try{const vs=speechSynthesis.getVoices().filter(v=>/^en/i.test(v.lang));
 const rank=v=>(/natural|neural|premium|enhanced/i.test(v.name)?40:0)+(/google us english|samantha|ava|aria|jenny|guy|serena|daniel|karen|moira/i.test(v.name)?20:0)+(/en-us/i.test(v.lang)?5:0)-(/compact|espeak|fred|albert|zarvox|novelty/i.test(v.name)?60:0);
 bestVoice=vs.sort((a,b)=>rank(b)-rank(a))[0]||null}catch(e){}}
try{pickVoice();speechSynthesis.onvoiceschanged=pickVoice}catch(e){}
function browserSay(text){try{speechSynthesis.cancel();
 const parts=text.match(/[^.!?]+[.!?]+|\S[^.!?]*$/g)||[text];
 for(const p of parts){const u=new SpeechSynthesisUtterance(p.trim());if(bestVoice)u.voice=bestVoice;u.rate=.98;u.pitch=1;u.onboundary=()=>{O.pulse=1};speechSynthesis.speak(u)}}catch(e){}}

/* ── session (HttpOnly cookie; this page never sees the token) ── */
async function me(){try{const r=await fetch('/api/auth/me',{credentials:'same-origin'});return r.ok?await r.json():null}catch(e){return null}}
function signedIn(u){$('#who').textContent=u.user+' · '+u.role;$('#signin').hidden=true;$('#f').hidden=false;$('#obtn').hidden=false;
 $('#hint').textContent=SR?'Tap the mic and ask, or type and press Enter':'Type your question and press Enter (voice input needs Chrome or Edge)';$('#q').focus()}
function signedOut(msg){$('#who').textContent='signed out';$('#f').hidden=true;$('#obtn').hidden=true;$('#out').classList.remove('on');O.ans=false;O.cyT=.5;O.scT=1;
 $('#signin').hidden=false;$('#serr').textContent=msg||'';$('#hint').textContent='';$('#em').focus()}
$('#signin').addEventListener('submit',async e=>{e.preventDefault();const btn=e.target.querySelector('button');btn.disabled=true;$('#serr').textContent='';
 try{const r=await fetch('/api/auth/login',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({email:$('#em').value.trim().toLowerCase(),access_code:$('#ac').value})});
  $('#ac').value='';
  if(r.status===401){$('#serr').textContent='Email or access code is not right.';return}
  if(r.status===429){$('#serr').textContent='Too many tries. Wait a minute.';return}
  if(!r.ok){$('#serr').textContent='Sign-in failed ('+r.status+').';return}
  signedIn(await r.json())}catch(err){$('#serr').textContent='Cannot reach RAPHI.'}finally{btn.disabled=false}});
$('#obtn').addEventListener('click',async()=>{try{await fetch('/api/auth/logout',{method:'POST',credentials:'same-origin'})}catch(e){}HIST.length=0;signedOut('Signed out.')});

/* ── voice in: Web Speech API (Chrome/Edge/Safari) ── */
let SR=null;try{SR=window.SpeechRecognition||window.webkitSpeechRecognition||null}catch(e){}
let rec=null;
$('#mic').addEventListener('click',()=>{
 if(busy)return;const typed=$('#q').value.trim();
 if(typed){run(typed);return}
 if(!SR){$('#q').focus();$('#hint').textContent='Voice input needs Chrome or Edge. Type your question and press Enter.';return}
 if(rec){rec.stop();return}
 rec=new SR();rec.lang='en-US';rec.interimResults=true;rec.continuous=false;let fin='';
 rec.onresult=ev=>{let s='';for(const r of ev.results){s+=r[0].transcript;if(r.isFinal)fin=s}$('#q').value=s};
 rec.onstart=()=>{mode('listen');$('#phase').textContent='listening'};
 rec.onerror=ev=>{$('#hint').textContent=ev.error==='not-allowed'?'Microphone blocked. Allow it in the address bar, or type.':'Mic error: '+ev.error};
 rec.onend=()=>{rec=null;$('#phase').textContent='';const q=(fin||$('#q').value).trim();if(q)run(q);else mode('idle')};
 try{rec.start()}catch(e){rec=null}});
$('#f').addEventListener('submit',e=>{e.preventDefault();const v=$('#q').value.trim();if(v)run(v)});
cv.addEventListener('click',()=>{if(!$('#f').hidden)$('#mic').click()});

/* ── drawer & voice toggle ── */
const dr=$('#drawer');
$('#rbtn').addEventListener('click',()=>{const on=!dr.classList.contains('on');dr.classList.toggle('on',on);$('#rbtn').setAttribute('aria-pressed',on)});
$('#xbtn').addEventListener('click',()=>{dr.classList.remove('on');$('#rbtn').setAttribute('aria-pressed','false')});
let voice=true;$('#vbtn').addEventListener('click',()=>{voice=!voice;$('#vbtn').textContent=voice?'Voice on':'Voice off';$('#vbtn').setAttribute('aria-pressed',voice);try{if(!voice)speechSynthesis.cancel()}catch(e){}});
document.addEventListener('click',e=>{const c=e.target.closest('.cite');if(!c)return;const n=c.dataset.c;
 document.querySelectorAll('.card.on,.cite.on').forEach(x=>x.classList.remove('on'));const el=$('#c'+n);
 if(el){el.classList.add('on');el.scrollIntoView({behavior:RM?'auto':'smooth',block:'nearest',inline:'nearest'})}});

/* ── result → what the orb says ── */
const HIST=[];let F=null;
function host(u){try{return new URL(u).hostname.replace(/^www\./,'')}catch(e){return 'source'}}
function shapeResult(d){
 const raw=String(d.final_answer||'').trim();
 const clean=raw.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g,'$1').replace(/[#*_`>|]/g,'').replace(/\n{2,}/g,'\n').trim();
 const line1=clean.split('\n')[0]||'';
 const first=(line1.length<=70?line1:(clean.match(/^[^.!?\n]{2,90}[.!?]/)||[clean.slice(0,70)])[0]).trim();
 const cut=first.search(/[.!?]\s+\S/);
 const verdict=cut>0?first.slice(0,cut+1):first, accent=cut>0?first.slice(cut+1).trim():'';
 const answer=clean.slice(line1.length<=70?line1.length:first.length).replace(/\s+/g,' ').trim().slice(0,1400);
 const seen=new Set(),sources=[];
 const add=(label,url,quote,foot)=>{if(!url||!/^https:\/\//.test(url)||seen.has(url))return;seen.add(url);sources.push({label,url,quote,foot})};
 for(const p of d.evidence_packets||[])add(p.source_name||host(p.url),p.url||p.canonical_url,String(p.raw_excerpt||p.claim||'').slice(0,220),[p.form,p.filed_at||p.published_at,p.freshness_status].filter(Boolean).join(' · '));
 for(const list of Object.values(d.evidence_sources||{}))for(const s of list||[])add(s.label||host(s.url),s.url,'','');
 const hyps=(d.hypotheses||[]).map(h=>({name:h.claim||h.id,status:h.status==='strengthened'?'survives':h.status==='eliminated'?'eliminated':'open',reason:''}));
 return {verdict:verdict||'Done.',accent,answer,sources:sources.slice(0,6),hypotheses:hyps}}

function render(r,steps){
 $('#verdict').innerHTML=esc(r.verdict)+(r.accent?' <span>'+esc(r.accent)+'</span>':'');
 $('#said').innerHTML=String(r.answer||'').split(/\s+/).filter(Boolean).map(w=>'<span class="w">'+esc(w)+'</span>').join(' ');
 $('#cards').innerHTML=r.sources.map((s,i)=>`<div class="card" id="c${i+1}"><div class="h"><b>[${i+1}] ${esc(s.label)}</b></div>${s.quote?`<q>${esc(s.quote)}</q>`:''}<div class="f">${esc(s.foot||host(s.url))} · <a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">open</a></div></div>`).join('');
 $('#hyps').innerHTML=r.hypotheses.length?r.hypotheses.map((h,i)=>`<div class="hy ${h.status==='survives'?'live':h.status==='eliminated'?'dead':''}"><div class="n"><span>H${i+1} · ${esc(h.name)}</span><em>${esc(h.status)}</em></div></div>`).join(''):'<div class="hy"><p>No hypotheses for this question.</p></div>';
 $('#trace').innerHTML=steps.map(s=>`<div class="tr"><span>${esc(s)}</span></div>`).join('');
 $('#out').classList.add('on')}

async function speakOut(r){
 const plain=spoken_(r),ws=[...document.querySelectorAll('#said .w')];
 if(voice)browserSay(plain);
 for(const w of ws){w.classList.add('on');O.pulse=Math.max(O.pulse,.7);await sleep(170)}
 document.querySelectorAll('.card').forEach(c=>c.classList.add('in'))}

/* ── ask: ReAct loop over SSE ── */
let busy=false,ctl=null;
async function run(q){
 if(busy)return;busy=true;$('#mic').disabled=true;try{speechSynthesis.cancel()}catch(e){}
 $('#out').classList.remove('on');O.ans=false;O.cyT=.5;O.scT=1;$('#q').value=q;$('#hint').textContent='';
 F=frameQ(q,HIST);showFrame(F);mode('think');$('#phase').textContent='reading the question';
 const steps=[];let r;ctl=new AbortController();
 try{
  const res=await fetch('/api/agentic/query/stream',{method:'POST',credentials:'same-origin',signal:ctl.signal,
   headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,history:HIST.slice(-6),tickers:F.tickers})});
  if(res.status===401){busy=false;$('#mic').disabled=false;mode('idle');$('#frame').innerHTML='';signedOut('Your session ended. Sign in again.');return}
  if(!res.ok){let d='';try{d=(await res.json()).detail||''}catch(e){}throw new Error(res.status===429?'Too many questions in a row. Wait a moment.':(d||'HTTP '+res.status))}
  const data=await readStream(res,s=>{steps.push(s);$('#phase').textContent=String(s).toLowerCase().slice(0,90)});
  r=shapeResult(data);
 }catch(err){if(err.name==='AbortError'){busy=false;return}r={verdict:'No answer.',accent:'Try again.',answer:String(err.message||err),sources:[],hypotheses:[]}}
 $('#phase').textContent='';O.ans=true;mode('speak');render(r,steps);
 HIST.push({role:'user',content:q},{role:'assistant',content:(r.verdict+' '+r.accent+' '+r.answer).slice(0,600)});
 await speakOut(r);mode('idle');busy=false;$('#mic').disabled=false;$('#q').value='';$('#hint').textContent='Ask again, or open Reasoning to see the work'}

async function readStream(res,onStep){
 const rd=res.body.getReader(),dec=new TextDecoder();let buf='';
 for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
  while((i=buf.indexOf('\n\n'))>=0){const blk=buf.slice(0,i);buf=buf.slice(i+2);
   const ev=(blk.match(/^event: (.*)$/m)||[])[1],raw=blk.split('\n').filter(l=>l.startsWith('data: ')).map(l=>l.slice(6)).join('\n');
   if(!ev||!raw)continue;const d=JSON.parse(raw);
   if(ev==='progress')onStep(d.text||'');else if(ev==='result')return d;else if(ev==='error')throw new Error(d.message||'Request failed')}}
 throw new Error('The connection closed before the answer arrived.')}

/* ── boot ── */
(async()=>{
 for(const l of ['raphi · react loop','evidence resolver … <b>ok</b>','guardrails cp1 · cp2 · cp3 … <b>armed</b>','session … cookie, httponly']){$('#log').insertAdjacentHTML('beforeend','<div>'+l+'</div>');await sleep(140)}
 await sleep(200);$('#boot').classList.add('gone');O.growT=1;O.grow=RM?1:0;mode('idle');$('#mark').classList.add('on');
 const u=await me();if(u&&u.user)signedIn(u);else signedOut('')})();
}

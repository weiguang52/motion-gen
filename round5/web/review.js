(() => {
  'use strict';
  const d = window.REVIEW;
  const $ = id => document.getElementById(id);
  const {models, names, labels, tags, summary:s, rows} = d;
  const byId = new Map(rows.map(r => [r.key,r]));
  const results = s.metrics;
  const focus = 'r5_4k';
  const passed = x => x.joint_decision ?? x.continuous_success ?? x.success;
  const pct = v => (v*100).toFixed(1)+'%';
  const plus = v => (v>0?'+':'')+(v*100).toFixed(1);
  const ci = v => plus(v.delta)+' ['+plus(v.lower)+', '+plus(v.upper)+']';
  const el = (tag, cls, text) => {
    const x=document.createElement(tag);
    if(cls)x.className=cls;
    if(text!==undefined)x.textContent=text;
    return x;
  };
  function button(text, fn, active=false) {
    const b=el('button', active?'active':'',text);
    b.onclick=fn;
    return b;
  }
  function table(root, heads, values, colored=false) {
    let div=root;
    if(!root.classList.contains('table')){
      div=el('div','table');root.append(div);
    }
    const tab=el('table');div.append(tab);
    const head=tab.createTHead(), body=tab.createTBody();
    for(const row of [heads,...values]){
      const line=(row===heads?head:body).insertRow();
      row.forEach((item,i)=>{
        const x=el(row===heads?'th':'td',colored && i===1+models.indexOf(focus)?'focus':'');
        if(item instanceof HTMLElement)x.append(item);else x.textContent=item;
        line.append(x);
      });
    }
  }
  function link(name,url){
    const l=el('a','',name);l.href=url;l.target='_blank';l.rel='noopener';return l;
  }
  const gName = d.extra?['单流对照']:['Lite 与 R4','R4 与 R5 单流'];
  const video = (r,g) => 'videos/'+g+'_'+r.key+'.mp4';
  const title = r => d.extra?d.probes[r.probe]:labels[r.action];
  const start = d.extra?'extra_X01-right-11':'primary_P01-express-211';
  const previousFor = m => m==='r4_single'?'pilot':'r4_single';
  const groupFor = m => !d.extra && m!=='r4_single'?1:0;
  const reports = () => window.report({d, $, el, link, jump, button, table, pct, ci, gName, video,
    byId, title, focus, reset, selectSet, goTop, results, filter});
  let which=rows[0].set, group=groupFor(focus), filtered=[], cur=null, cache=null, pos=0, playing=true, last=0;
  let angle=0, initial=0, art=[], deltaTime=0, ratings={};
  const classes={express:'地坐表达',hold:'静止',rise:'起立',no_prefix:'无前缀'};
  const localKey='motion-review-v5-'+s.scores_sha256.slice(0,16);
  try{ratings=JSON.parse(localStorage.getItem(localKey)||'{}')||{};}catch{}
  const filters=['kind','act','length','seed','search','status'];
  const countRating=()=>{$('saved').textContent='　已保存 '+Object.keys(ratings).length+' 条';};
  const goTop=()=>$('view').scrollIntoView({block:'start'});
  const clean=()=>{cache=null;cur=null;art=[];$('body').hidden=true;};
  const mark=x=>x?'通过':'未过';
  const target=()=>$('target').value||focus;
  const stat=r=>r.scores[target()];
  const extended=()=>['r5_2k','r5_4k'].includes(target());
  function reset(){filters.forEach(q=>{$(q).value='';});}
  function jump(key,scroll=true){
    const r=byId.get(key);
    if(!r)return;
    reset();selectSet(r.set,key);
    if(scroll)goTop();
  }
  function selectSet(tag,key){
    which=tag;
    $('sets').replaceChildren(...Object.entries(tags).map(([k,v])=>
      button(v+'　'+rows.filter(r=>r.set===k).length,()=>{reset();selectSet(k);},k===tag)));
    filter(key);
  }
  function filter(wanted){
    const [type,act,n,seed,search,status]=filters.map(k=>$(k).value.trim());
    const q=search.toLowerCase(), previous=previousFor(target());
    filtered=rows.filter(r=>{
      if(r.set!==which || (type&&r.kind!==type) || (act&&r.action!==act) || (n&&+n!==r.n)
        || (seed&&+seed!==r.seed))return false;
      if(q && !(r.id+' '+r.prompt+' '+r.action+' '+title(r)).toLowerCase().includes(q))return false;
      if(status==='different')return passed(r.scores.r5_2k)!==passed(r.scores.r5_4k);
      const a=stat(r), ok=passed(a), prev=passed(r.scores[previous]);
      return !status || ({pass:ok,fail:!ok,gain:ok&&!prev,lost:!ok&&prev,
        feet:a.warning,edge:a.seam_ok===false,side:a.wrong_only||a.both_sides})[status];
    });
    $('case').replaceChildren(...filtered.map(r=>new Option(r.id+'　'+title(r)+' · '+(r.n/30)+' 秒  /  '+mark(passed(stat(r))),r.key)));
    $('prev').disabled=$('next').disabled=filtered.length<2;
    if(filtered.length===0){
      clean();$('position').textContent='0 条';$('message').textContent='当前条件下没有案例。可切换题集或清空筛选。';return;
    }
    const key=wanted||cur?.key;
    choose(filtered.find(r=>r.key===key)||filtered[0]);
  }
  function reason(m){
    const a=cur.scores[m], out=el('div','reason');
    function tag(text,v){if(v!==undefined)out.append(el('span',v?'ok':'bad',(v?'✓ ':'× ')+text));}
    if(cur.kind==='express'){
      tag('坐稳',a.floor);tag('动作',a.action_ok);tag('单侧',a.side_ok);
    }else if(cur.kind==='rise'){tag('站稳',a.high_tail);tag('起立过程',a.continuous_success);}
    else if(cur.kind==='hold'){tag('坐稳',a.floor);tag('静止',a.still);}
    else tag('单段动作',a.success);
    tag('接缝',a.seam_ok);
    if(a.warning)out.append(el('span','bad',a.below_warn?'下穿警报':a.above_warn?'悬空警报':'足高警报'));
    tag('顺序内挥手',a.wave_in_phase);
    const v=a.movement;
    if(v){
      const key={not_lifted:'未抬起',brief:'抬起太短',width:'幅度不足',reversal:'换向不足',
        amplitude:'幅度不足',no_return:'缺少回摆',wrong_axis:'主轴偏差',bow:'伴随弯腰',
        height:'高度不足',travel:'位移不足',coordination:'两侧不同步',both:'双侧同时命中'};
      if(key[v.reason])out.append(el('span','bad',key[v.reason]));
      if(v.width!==undefined)out.append(el('span','muted',
        (cur.action==='open'?'双臂较窄侧 ':'腕横幅 ')+v.width.toFixed(1)+' cm'));
      if(v.pitch!==undefined)out.append(el('span','muted',
        '俯仰 '+v.pitch.toFixed(1)+'° · 偏航 '+v.yaw.toFixed(1)+'°'));
      if(v.repeat!==undefined && cur.n===180)tag('两半均命中',v.repeat);
    }
    out.append(el('span','muted','足低零 '+pct(a.y_neg)));
    return out;
  }
  function rating(){
    const box=$('rating');box.replaceChildren();$('notice').textContent='';
    for(const m of models){
      const v=ratings[cur.key]?.[m]||{}, art=el('article');art.append(el('b','',names[m]));
      for(const [key,text] of [['semantic','语义'],['natural','自然度'],['comment','备注']]){
        const label=el('label','',text);
        const x=el(key==='comment'?'textarea':'select');
        if(key!=='comment')for(const value of ['','1','2','3','4','5'])x.add(new Option(value||'待评',value));
        x.id=key+'_'+m;x.value=v[key]||'';label.append(x);art.append(label);
      }
      box.append(art);
    }
    countRating();
  }
  function save(){
    if(!cur)return;
    const item={};let filled=false;
    for(const m of models){
      const v={};
      for(const k of ['semantic','natural','comment']){v[k]=$(k+'_'+m).value.trim();if(v[k])filled=true;}
      item[m]=v;
    }
    if(!filled){$('notice').textContent='请先评分或填写备注。';return;}
    ratings[cur.key]=item;
    try{
      localStorage.setItem(localKey,JSON.stringify(ratings));
      $('notice').textContent='已保存 '+cur.id;
    }catch{$('notice').textContent='浏览器存储不可用，本次评分只在内存中。请导出。';}
    countRating();
  }
  function cards(){
    $('models').replaceChildren();
    if(d.groups.length>1){
      d.groups.forEach((g,i)=>$('models').append(button(gName[i],()=>{
        if(group===i)return;
        $('target').value=i?focus:'r4_single';
        if(!i&&$('status').value==='different')$('status').value='';
        group=i;
        const old=cur.key;
        $('status').value='';filter(old);
      },group===i)));
    }
    const list=d.groups[group];
    $('movie').hidden=!(d.clips.includes(cur.key)||(group===1 && d.failures.includes(cur.key)));$('movie').href=video(cur,group);
    const root=$('players');root.dataset.n=list.length;root.replaceChildren();art=[];
    for(const m of list){
      const box=el('article','card'), top=el('div','top'), a=cur.scores[m], ok=passed(a);
      top.append(el('b','',names[m]),el('span',ok?'chip ok':'chip',mark(ok)));
      const can=el('canvas'), txt=el('div','readout','正在读取骨架…');
      can.setAttribute('aria-label',names[m]+' '+labels[cur.action]);
      box.append(top,can,txt,reason(m));root.append(box);
      art.push([can,txt,models.indexOf(m)]);
      let dragging=null;
      can.onpointerdown=e=>{can.setPointerCapture(e.pointerId);dragging=[e.clientX,angle];};
      can.onpointermove=e=>{if(dragging){angle=dragging[1]+.014*(e.clientX-dragging[0]);draw();}};
      can.onpointerup=can.onpointercancel=()=>{dragging=null;};
    }
  }
  function choose(r){
    cur=r;cache=null;pos=0;last=0;angle=0;deltaTime=0;
    $('case').value=r.key;$('position').textContent=(filtered.indexOf(r)+1)+' / '+filtered.length;
    $('body').hidden=false;$('message').textContent='';
    $('label').textContent=title(r)+'　·　'+classes[r.kind]+'　/　'+(r.n/30)+' 秒　/　种子 '+r.seed;
    $('prompt').textContent=r.prompt;
    const alt=(r.set==='primary'?'swap':'primary')+'_'+r.id;
    $('swap').hidden=d.extra||!r.h || r.set==='explicit';
    $('swap').textContent='看 '+((270-r.n)/30)+' 秒';
    $('swap').onclick=()=>jump(alt,false);
    $('rewrite').hidden=d.extra||r.kind!=='express'||r.set==='swap';
    $('rewrite').textContent=r.set==='explicit'?'看隐式原题':'看明确留坐';
    $('rewrite').onclick=()=>jump((r.set==='explicit'?'primary':'explicit')+'_'+r.id,false);
    const trip=$('triplet');trip.replaceChildren();
    if(d.extra){
      for(const id of ['X01','X02']){
        const key='extra_'+id+'-'+r.probe+'-'+r.seed;
        trip.append(button('来源 '+id,()=>jump(key,false),key===r.key));
      }
      for(const k of ['hold','rise','wave_first','rise_first']){
        const key='extra_'+r.prefix+'-'+k+'-'+r.seed;
        trip.append(button(d.probes[k],()=>jump(key,false),key===r.key));
      }
    }
    if(r.h&&!d.extra)for(const kind of ['express','hold','rise']){
      let key=(r.set==='explicit'?'primary':r.set)+'_'+r.prefix+'-'+kind+'-'+r.seed;
      trip.append(button(classes[kind],()=>jump(key,false),key===r.key));
    }
    $('cut').disabled=!r.h;$('mark').hidden=!r.h;
    $('mark').style.left='calc(8px + (100% - 16px) * '+(r.h/(r.n+r.h-1))+')';
    $('frame').max=r.n+r.h-1;$('frame').value=0;
    rating();cards();
    const script=el('script');script.src='poses/'+r.key+'.js';
    script.onerror=()=>{if(cur?.key===r.key)$('message').textContent='回放文件缺失，请检查 poses 文件夹。';script.remove();};
    script.onload=()=>script.remove();
    document.head.append(script);
  }
  const joints=(m,t)=>cache.subarray((m*(cur.h+cur.n)+t)*72,(m*(cur.h+cur.n)+t+1)*72);
  window.loadBody = ([key,scale,src]) => {
    if(key!==cur?.key)return;
    const bytes=atob(src), view=new DataView(new ArrayBuffer(bytes.length));
    if(bytes.length!==models.length*(cur.n+cur.h)*144||scale!==cur.scale){
      $('message').textContent='回放长度校验失败';return;
    }
    for(let i=0;i<bytes.length;i++)view.setUint8(i,bytes.charCodeAt(i));
    cache=new Float32Array(bytes.length/2);
    for(let i=0;i<cache.length;i++)cache[i]=view.getInt16(2*i,true)/scale;
    const a=joints(0,Math.max(0,cur.h-1));
    initial=Math.atan2(a[53]-a[50],a[48]-a[51]);
    draw();
  };
  const bone=[];
  for(const [chain,k] of [[[0,1,4,7,10],1],[[0,2,5,8,11],2],[[0,3,6,9,12,15,23],0],
    [[9,13,16,18,20],1],[[9,14,17,19,21],2]]){
    for(let i=1;i<chain.length;i++)bone.push([chain[i-1],chain[i],k]);
  }
  function paint(can,txt,m){
    const a=joints(m,pos), ref=joints(0,Math.max(cur.h-1,0)), ctx=can.getContext('2d');
    const w=can.clientWidth,h=can.clientHeight, pixel=Math.min(2,devicePixelRatio||1);
    if(!w||!h)return;
    const areaW=Math.round(w*pixel),areaH=Math.round(h*pixel);
    if(can.width!==areaW||can.height!==areaH){can.width=areaW;can.height=areaH;}
    ctx.setTransform(pixel,0,0,pixel,0,0);ctx.clearRect(0,0,w,h);
    const c=Math.cos(initial+angle),s=Math.sin(initial+angle),follow=$('follow').checked;
    const cx=follow?a[0]:ref[0],cz=follow?a[2]:ref[2];
    const scale=Math.min(h/2.39,w/2.30)*(follow?1:.73);
    const proj=(x,y,z)=>[(x-cx)*c*scale-(z-cz)*s*scale+w*.5,
      h*.877-y*scale+((x-cx)*s+(z-cz)*c)*scale*.13, x*s+z*c];
    function line(p,q,col,size){
      ctx.beginPath();ctx.strokeStyle=col;ctx.lineWidth=size;
      ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();
    }
    function dot(p,r,col){
      ctx.fillStyle=col;ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fill();
    }
    ctx.lineJoin=ctx.lineCap='round';
    const anchorX=Math.round(cx*4)/4,anchorZ=Math.round(cz*4)/4;
    for(let t=-10;t<=10;t++){
      const x=anchorX+t*.25,z=anchorZ+t*.25;
      line(proj(x,0,anchorZ-2.5),proj(x,0,anchorZ+2.5),'#e1e8eb',.85);
      line(proj(anchorX-2.5,0,z),proj(anchorX+2.5,0,z),'#e1e8eb',.85);
    }
    const points=Array.from({length:24},(_,i)=>proj(a[i*3],a[i*3+1],a[i*3+2]));
    const depth=p=>points[p[0]][2]+points[p[1]][2];
    const colors=['#405667','#1479ba','#dd641f'];
    for(const [i,j,k] of bone.slice().sort((a,b)=>depth(a)-depth(b))){
      line(points[i],points[j],'#fff',7);line(points[i],points[j],colors[k],4.5);
      if(j<22)dot(points[j],j>=20?5:3,colors[k]);
    }
    dot(points[0],5,colors[0]);dot(points[15],11,'#172f41');
    line(points[15],points[22],'#e5ac27',3.7);dot(points[22],3,'#c58b0b');
    const foot=Math.min(a[22],a[25],a[31],a[34]);
    txt.textContent='骨盆 '+(a[1]*100).toFixed(1)+' cm　最低足点 '+(foot*100).toFixed(1)+' cm';
  }
  function draw(){
    if(!cur||!cache)return;
    for(const args of art)paint(...args);
    const dt=pos-cur.h;
    $('frame').value=pos;
    $('time').textContent=(dt<0?'历史':cur.h&&dt<3?'接缝':'生成')+' '+(dt/30).toFixed(2)+' s';
    $('idx').textContent=(pos+1)+' / '+(cur.n+cur.h);
  }
  function followTime(now){
    if(playing && cache && cur){
      if(last)deltaTime+=Math.min(100,now-last)*.03*Number($('speed').value);
      if(deltaTime>=1){
        const frames=Math.floor(deltaTime);
        pos=(pos+frames)%(cur.h+cur.n);deltaTime-=frames;draw();
      }
      last=now;
    }else last=0;
    requestAnimationFrame(followTime);
  }
  function status(on){playing=on;$('play').textContent=playing?'暂停':'播放';}
  function seek(frame){
    if(!cur)return;
    status(false);pos=Math.max(0,Math.min(cur.h+cur.n-1,frame));draw();
  }
  function move(dir){if(filtered.length)choose(filtered[(filtered.indexOf(cur)+dir+filtered.length)%filtered.length]);}
  window.addEventListener('keydown',e=>{
    if(e.altKey || e.ctrlKey || e.metaKey || /INPUT|SELECT|TEXTAREA|BUTTON|SUMMARY/.test(e.target.tagName))return;
    if(e.key===' '){e.preventDefault();status(!playing);}
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();seek(pos+(e.key==='ArrowLeft'?-1:1));}
  });
  for(const [k,n] of Object.entries(labels))$('act').add(new Option(n,k));
  for(const k of [...new Set(rows.map(r=>r.seed))].sort((a,b)=>a-b))$('seed').add(new Option(k,k));
  if(models.includes('r5_4k')){
    $('compareSelect').hidden=false;
    for(const key of (d.extra?['r5_2k','r5_4k']:['r4_single','r5_2k','r5_4k'])){
      $('target').add(new Option(names[key]+' 对 '+names[previousFor(key)],key));
    }
    $('target').value=focus;
    $('status').add(new Option('2k / 4k 分歧','different'));
    $('target').onchange=()=>{
      if($('status').value==='different'&&!extended())$('status').value='';
      group=groupFor(target());
      filter();
    };
  }
  for(const k of filters)$(k).addEventListener(k==='search'?'input':'change',()=>{
    if(k==='status'&&$('status').value==='different'){
      if(!extended())$('target').value=focus;
      group=groupFor(target());
    }
    filter();
  });
  $('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
  $('case').onchange=()=>choose(byId.get($('case').value));
  $('play').onclick=()=>status(!playing);
  $('frame').oninput=()=>seek(Number($('frame').value));
  $('cut').onclick=()=>seek(cur.h);
  $('back').onclick=()=>seek(pos-1);$('ahead').onclick=()=>seek(pos+1);
  $('follow').onchange=draw;
  for(const [k,a] of [['front',0],['side',Math.PI/2],['angle',Math.PI/4]])$(k).onclick=()=>{angle=a;draw();};
  window.addEventListener('resize',draw);
  reports();
  document.querySelectorAll('[data-pick]').forEach(b=>b.onclick=()=>jump(b.dataset.pick,false));
  $('save').onclick=save;
  $('download').onclick=()=>{
    const payload={protocol:s.protocol,score_digest:s.scores_sha256,models,ratings};
    const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'});
    const url=URL.createObjectURL(blob);
    const a=link('导出',url);a.download='lite-r5-'+(d.extra?'extra':'main')+'-'+new Date().toISOString().slice(0,10)+'.json';
    a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
  };
  jump(byId.has(location.hash.slice(1))?location.hash.slice(1):start,false);
  requestAnimationFrame(followTime);
})();

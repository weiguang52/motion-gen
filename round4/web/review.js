(() => {
  'use strict';
  const d = window.REVIEW;
  const $ = id => document.getElementById(id);
  const {models, names, labels, tags, summary:s, rows} = d;
  const byId = new Map(rows.map(r => [r.key,r]));
  const results = s.metrics;
  const focus = models.includes('pilot')?'pilot':'round3';
  const passed = x => x.continuous_success ?? x.success;
  const ms = v => (v*1000).toFixed(0);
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
  const gName = ['原版与两轮 2k','2k 与双种子 10k'];
  const video = (r,g) => 'videos/'+g+'_'+r.key+'.mp4';
  function reports(){
    const info=results[focus];
    const ok=s.decision.pilot?.passed;
    $('lead').textContent=ok===undefined?'对照基线核查':
      (ok?'2k 达到预设扩训条件。':'2k 未达到全部扩训条件。')+
      '同一段地坐历史，分别要求表达、静止和起立。';
    for(const [name,total,val] of [
      ['3 秒 · 坐稳并完成表达',200,x=>x.duration['90'].express.continuous_success],
      ['6 秒 · 坐稳并完成表达',200,x=>x.duration['180'].express.continuous_success],
      ['命中且仅使用指定侧',80,x=>x.express.side],
      ['无前缀单段',160,x=>x.decision_metrics.single]
    ]){
      const box=el('div');
      box.append(el('span','',name),el('b','',val(info)+' / '+total),
          el('small','',names[focus]+'　·　上轮 '+val(results.round3)));
      $('kpi').append(box);
    }
    const cols=['指标',...models.map(m=>names[m])];
    const values = fields => fields.map(([label,fn])=>[label,...models.map(m=>fn(results[m],m))]);
    table($('comparison'),cols,values([
      ['隐式留坐 / 200',x=>x.express.floor],
      ['明确留坐 / 200',x=>x.explicit.floor],
      ['仅检查目标动作 / 200',x=>x.express.action_ok],
      ['命中且单侧正确 / 80',x=>x.express.side],
      ['隐式连续表达 / 200',x=>x.express.continuous_success],
      ['明确留坐并完成表达 / 200',x=>x.explicit.continuous_success],
      ['连续静止 / 200',x=>x.hold.continuous_success],
      ['起立终点正确 / 200',x=>x.rise.success],
      ['完整起立 / 200',x=>x.rise.continuous_success],
      ['同起点三项全过 / 200',x=>x.all_three],
      ['合格接缝 / 600',x=>x.decision_metrics.seam],
      ['无前缀上身 / 100',x=>x.decision_metrics.single-x.daily],
      ['无前缀其他日常 / 60',x=>x.daily],
      ['无前缀合计 / 160',x=>x.decision_metrics.single],
    ]),true);
    if(s.decision.pilot){
      const root=$('gates');
      const delta=s.interval.pilot.round3;
      const conditions={single:'无前缀与原版逐元素一致且 110/160',side:'单侧 ≥ 57/80',
        hold:'静止 ≥ 195/200',rise:'完整起立 ≥ 96/200',seam:'接缝 ≥ 589/600',
        express_warn:'表达足高警报率低于 56/200',passed_rise_warn:'通过起立中的警报率低于 15/96',
        gain_90:'3 秒差值区间下界 > 0',gain_180:'6 秒差值区间下界 > 0'};
      root.append(el('h3','','扩训门槛与不确定性'));
      const no=Object.entries(s.decision.pilot.checks).filter(([,v])=>!v).map(([k])=>conditions[k]);
      root.append(el('p',no.length?'bad':'ok',no.length?'未过项目为 '+no.join('、')+'。':'2k 通过全部预设条件。'),
        el('p','','本轮 2k 减上轮 2k，单位为百分点。方括号给出配对 95% 区间。'));
      table(root,['指标','差值及区间','新增通过','丢失','分组'],[
        ['3 秒连续表达','90'],['6 秒连续表达','180'],['原题连续表达','express'],['单侧','side'],
        ['静止','hold'],['完整起立','rise'],['接缝','seam'],['无前缀','single']
      ].map(([k,key])=>[k,ci(delta[key]),delta[key].gains,delta[key].losses,delta[key].clusters]));
      const detail=el('details');
      detail.append(el('summary','','查看全部晋级条件'));
      for(const [k,v] of Object.entries(s.decision.pilot.checks))detail.append(el('p',v?'ok':'bad',(v?'通过　':'未过　')+conditions[k]));
      root.append(detail);
    }
    const duration=[];
    for(const [name,k] of [['连续表达','express'],['静止','hold'],['完整起立','rise']]){
      for(const n of ['90','180'])duration.push([name+' · '+(+n/30)+' 秒',x=>x.duration[n][k].continuous_success]);
      duration.push([name+' · 两种时长都过',x=>x.both[k]]);
    }
    table($('duration'),cols,values(duration),true);
    table($('actions'),['动作',...cols.slice(1)],values(Object.keys(info.action).map(k=>[
      button(labels[k],()=>{reset();$('kind').value='express';$('act').value=k;selectSet('primary');goTop();}),
      x=>x.action[k].continuous_success
    ])),true);
    table($('feet'),cols,values([
      ['表达 · 足高警报 / 200',x=>x.ground.express.warning],
      ['表达 · 下穿 / 悬空',x=>x.ground.express.below_warn+' / '+x.ground.express.above_warn],
      ['表达 · 最低点低于 0 的帧',x=>pct(x.ground.express.y_neg)],
      ['全部起立 · 足高警报 / 200',x=>x.ground.rise.warning],
      ['通过起立 · 足高警报 / 通过数',x=>x.ground.rise_passed.n?x.ground.rise_passed.warning+' / '+x.ground.rise_passed.n:'—'],
      ['通过起立 · 下穿 / 悬空',x=>x.ground.rise_passed.n?x.ground.rise_passed.below_warn+' / '+x.ground.rise_passed.above_warn:'—'],
      ['接缝角速 P95 (°/s)',x=>x.p95.seam_deg_s.toFixed(1)],
      ['接缝骨盆位移 P95 (mm)',x=>ms(x.p95.seam_root_m)],
      ['偏航变化 P95 (°)',x=>x.p95.yaw_deg.toFixed(1)],
      ['冗余坐标与 FK 平均差 (mm)',x=>x.fk_mm.toFixed(2)]
    ]),true);
    if(d.halves){
      const detail=$('gesturecheck');
      detail.append(el('h3','','右手挥动，失败在哪一步？'),
          el('p','','原题 20 条右挥手。下面依次核对抬手、持续 15 帧、横向幅度和换向。单看右手轨迹，不要求坐稳，逐条归入一项。'));
      const src=rows.filter(r=>r.set==='primary'&&r.kind==='express'&&r.action==='wave_r');
      table(detail,cols,[['未抬到指定位置','not_lifted'],['抬起时间短','brief'],
        ['横向幅度不足 10.5 cm','width'],['缺少明显峰或谷','reversal'],['右手轨迹通过','hit']]
        .map(([name,k])=>[name,...models.map(m=>src.filter(r=>r.scores[m].wave.reason===k).length)]),true);
      detail.append(el('h3','','6 秒前后半段都完成动作了吗？'),el('p','',
        '左右挥手、点头、摇头、拍手五类共 100 条。要求全段通过，且前后各 3 秒都能单独检出目标动作。只用于分析时长，有些原文只要求做一次。'));
      table(detail,cols,[['两半均检出 / 100',...models.map(m=>d.halves[m])]],true);
      const fine=$('smallerrors');
      fine.append(el('p','','下表把 200 次起立的所有生成帧合并，长片段权重更高。超出零平面可发生在单帧，未触发上表的大幅警报也可能出现下穿。'));
      table(fine,cols,[
        ['至少一帧低于 0 / 200',...models.map(m=>d.contact[m].cases_negative)],
        ['至少一帧低于 −5 cm / 200',...models.map(m=>d.contact[m].cases_min_5cm)],
        ['低于零平面帧占比',...models.map(m=>pct(d.contact[m].negative_frames))],
        ['按题平均的负高度帧占比',...models.map(m=>pct(d.contact[m].negative_case_average))],
        ['负高度帧平均下穿 (mm)',...models.map(m=>d.contact[m].negative_depth_mm.toFixed(1))],
        ['最低点低于 −2 cm 的帧占比',...models.map(m=>pct(d.contact[m].neg_2cm))]
      ],true);
      if(d.wording){
        detail.append(el('h3','','附加实验 · 明确要求反复挥手'),el('p','',
          '取左右挥手的同一批历史分别要求左手和右手。每个时长、每侧各 40 条，比较原句和增加先抬手再反复挥动的句子。未计入扩训判据。'));
        const data=[];
        for(const side of ['wave_r','wave_l'])for(const n of ['90','180']){
          const k=side+'_'+n;
          const x=d.wording.pilot[k],y=d.wording.base[k];
          data.push([labels[side]+' · '+n/30+' 秒',y.side_ok.original+' → '+y.side_ok.repeated,
            x.side_ok.original+' → '+x.side_ok.repeated,x.continuous_success.original+' → '+x.continuous_success.repeated]);
        }
        table(detail,['指令','原版单侧','本轮 2k 单侧','本轮 2k 联合通过'],data);
      }
    }
    if(d.controls){
      const v=$('ablation');
      v.append(el('h3','','推理消融'),el('p','','同一权重和噪声下分别关闭指定模块。它衡量模块在推理时的影响，不能直接分离训练损失的贡献。'));
      const tests=[['去掉无前缀隔离','ungated','no_prefix','success'],
        ['去掉上身教师流','no_teacher','express','continuous_success'],
        ['去掉高度分支','no_height','rise','continuous_success'],
        ['去掉 LoRA 与条件输入 · 表达','no_delta','express','continuous_success'],
        ['仅保留预设约束和教师 · 表达','prior_only','express','continuous_success'],
        ['仅保留预设约束和教师 · 起立','prior_only','rise','continuous_success']];
      table(v,['条件','消融后','本轮 2k','题数'],tests.map(([l,k,g,f])=>[l,...d.controls[k].counts[g][f]]));
    }
    if(d.timing){
      const v=$('timing');
      v.append(el('h3','','单请求时延'),el('p','','RTX 4090，每个时长 20 条，包含实时文本编码、采样和 FK。单位为毫秒，未计网络、模型加载和渲染。'));
      table(v,['模型','时长','P50','P95','去噪 P50'],Object.entries(d.timing).map(([k,r])=>{
        const [m,n]=k.split('_');return [names[m],n/30+' 秒',...r.total.map(x=>x.toFixed(1)),r.denoise[0].toFixed(1)];
      }));
    }
    $('mp4intro').textContent=d.clips.length+' 道预选题，含 P01 和 P11 的两种时长。橙色是人物右侧，蓝色是人物左侧。点击标题进入逐帧回放。';
    d.clips.forEach(k=>{
      const r=byId.get(k), box=el('article');
      box.append(button(r.id+'　'+labels[r.action],()=>jump(k)),el('small','',tags[r.set]+'　/　'+(r.n/30)+' 秒'));
      d.groups.forEach((_,idx)=>box.append(link(gName[idx]+' ↗',video(r,idx))));
      $('clips').append(box);
    });
  }
  // Viewer and controls
  let which='primary', group=0, filtered=[], cur=null, cache=null, pos=0, playing=true, last=0;
  let angle=0, initial=0, art=[], deltaTime=0, ratings={};
  const classes={express:'地坐表达',hold:'静止',rise:'起立',no_prefix:'无前缀'};
  const localKey='motion-review-v4-'+s.scores_sha256.slice(0,16);
  try{ratings=JSON.parse(localStorage.getItem(localKey)||'{}')||{};}catch{}
  const filters=['kind','act','length','seed','search','status'];
  const countRating=()=>{$('saved').textContent='　已保存 '+Object.keys(ratings).length+' 条';};
  const goTop=()=>$('view').scrollIntoView({block:'start'});
  const clean=()=>{cache=null;cur=null;art=[];$('body').hidden=true;};
  const mark=x=>x?'通过':'未过';
  const stat=r=>r.scores[focus];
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
    const q=search.toLowerCase();
    filtered=rows.filter(r=>{
      if(r.set!==which || (type&&r.kind!==type) || (act&&r.action!==act) || (n&&+n!==r.n)
        || (seed&&+seed!==r.seed))return false;
      if(q && !(r.id+' '+r.prompt+' '+labels[r.action]).toLowerCase().includes(q))return false;
      const a=stat(r), ok=passed(a), prev=passed(r.scores.round3);
      return !status || ({pass:ok,fail:!ok,gain:ok&&!prev,lost:!ok&&prev,
        feet:a.warning,edge:a.seam_ok===false,side:a.wrong_only||a.both_sides})[status];
    });
    $('case').replaceChildren(...filtered.map(r=>new Option(r.id+'　'+labels[r.action]+' · '+(r.n/30)+' 秒  /  '+mark(passed(stat(r))),r.key)));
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
    if(a.wave){
      const v=a.wave;
      const label={not_lifted:'未抬起',brief:'持续不足',width:'幅度不足',reversal:'换向不足',hit:'轨迹达标'};
      out.append(el('span','muted','腕部横向 '+v.range_cm.toFixed(1)+' cm · 峰/谷 '+v.peak_counts.join('/')+' · '+label[v.reason]));
    }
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
      d.groups.forEach((g,i)=>$('models').append(button(gName[i],()=>{group=i;cards();draw();},group===i)));
    }
    const list=d.groups[group];
    $('movie').hidden=!d.clips.includes(cur.key);$('movie').href=video(cur,group);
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
    $('label').textContent=labels[r.action]+'　·　'+classes[r.kind]+'　/　'+(r.n/30)+' 秒　/　种子 '+r.seed;
    $('prompt').textContent=r.prompt;
    const alt=(r.set==='primary'?'swap':'primary')+'_'+r.id;
    $('swap').hidden=!r.h || r.set==='explicit';
    $('swap').textContent='看 '+((270-r.n)/30)+' 秒';
    $('swap').onclick=()=>jump(alt,false);
    $('rewrite').hidden=r.kind!=='express'||r.set==='swap';
    $('rewrite').textContent=r.set==='explicit'?'看隐式原题':'看明确留坐';
    $('rewrite').onclick=()=>jump((r.set==='explicit'?'primary':'explicit')+'_'+r.id,false);
    const trip=$('triplet');trip.replaceChildren();
    if(r.h)for(const kind of ['express','hold','rise']){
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
  for(const k of filters)$(k).addEventListener(k==='search'?'input':'change',()=>filter());
  $('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
  $('case').onchange=()=>choose(byId.get($('case').value));
  $('play').onclick=()=>status(!playing);
  $('frame').oninput=()=>seek(Number($('frame').value));
  $('cut').onclick=()=>seek(cur.h);
  $('back').onclick=()=>seek(pos-1);$('ahead').onclick=()=>seek(pos+1);
  $('follow').onchange=draw;
  for(const [k,a] of [['front',0],['side',Math.PI/2],['angle',Math.PI/4]])$(k).onclick=()=>{angle=a;draw();};
  window.addEventListener('resize',draw);
  document.querySelectorAll('[data-pick]').forEach(b=>b.onclick=()=>jump(b.dataset.pick,false));
  $('save').onclick=save;
  $('download').onclick=()=>{
    const payload={protocol:s.protocol,score_digest:s.scores_sha256,models,ratings};
    const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'});
    const url=URL.createObjectURL(blob);
    const a=link('导出',url);a.download='lite-r4-review-'+new Date().toISOString().slice(0,10)+'.json';
    a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
  };
  reports();
  jump(byId.has(location.hash.slice(1))?location.hash.slice(1):'primary_P01-express-211',false);
  requestAnimationFrame(followTime);
})();

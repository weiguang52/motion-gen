'use strict';
window.report = function({d, $, el, link, jump, button, table, pct, ci, gName, video,
                          byId, title, focus, reset, selectSet, goTop, results}) {
  const {models, names, labels, tags, summary:s} = d;
  const namesOnly = models.map(m=>names[m]);
  const root=$('tables');
  const val = (m,k)=>results[m][k].joint_decision;
  const choose=(key,field='act',tag='primary')=>{
    reset();$(field).value=key;
    if(field==='act'&&tag==='primary')$('kind').value='express';
    selectSet(tag);goTop();
  };
  const kpi=(name,x,y,hint)=>{
    const box=el('div');
    box.append(el('span','',name),el('b','',x+' / '+y),el('small','',hint));$('kpi').append(box);
  };
  const add=(head,txt,name)=>{
    root.append(el('h3','',head));
    if(txt)root.append(el('p','',txt));
    const div=el('div','table');if(name)div.id=name;
    root.append(div);return div;
  };
  const columns=(where,first,items)=>table(where,[first,...namesOnly],
    items.map(([label,fn])=>[label,...models.map(m=>fn(results[m],m))]),true);
  const notice=$('takeaway');notice.hidden=false;
  const second='r5_2k', reference='r4_single';
  if(d.extra){
    document.querySelector('h1').textContent='换一个起点，还能听懂吗？';
    document.querySelectorAll('.formal').forEach(x=>x.hidden=true);
    $('lead').textContent='两组额外地坐来源，16 种改写与组合指令，每组 5 个采样种子。以下数字只用于补测。';
    $('scoreTitle').textContent='补测明细';
    $('scoreIntro').textContent='每种指令共 10 条，单击名称查看。顺序题要求恰当阶段的单侧挥手和完整起立都命中。';
    notice.append(el('span','','两个来源组和演员均未参与本轮微调。不能证明原版预训练从未见过它们。顺序判断检查目标阶段，未排除其他阶段也挥手。'),
                  link('返回正式题 ↗','../index.html'));
    $('kind').querySelector('[value="no_prefix"]').remove();
    const keys=['no_rise','no_left','wave_first','rise_first'];
    $('picks').replaceChildren(...keys.map(k=>button(d.probes[k],()=>jump('extra_X01-'+k+'-11',false))));
    for(const k of keys)kpi('4k · '+d.probes[k],val(focus,k),10,'R4 单流 '+val(reference,k)+'　 /　R5 2k '+val(second,k));
    columns($('comparison'),'补测动作',Object.entries(d.probes).map(([k,n])=>
      [button(n,()=>choose('-'+k+'-','search','extra')),x=>x[k].joint_decision]));
    const q=add('怎样读顺序题','起立成功不代表挥手时机正确。前项是完整起立通过数，后项是在指定阶段也正确挥手的通过数。');
    columns(q,'起立 / 同时达成', ['wave_first','rise_first'].map(k=>
      [d.probes[k],x=>x[k].continuous_success+' / '+x[k].joint_decision]));
    const p=add('原文保留检查','以下任一句的动作时机仍需对照录像判断。保留文字只说明没有改写，不保证模型执行正确。');
    table(p,['请求','保留原文','允许周期引导'],Object.entries(s.parser).map(([k,x])=>
      [d.probes[k],x.motion===d.rows.find(r=>r.probe===k).prompt?'是':'剥离冗余姿态词',x.simple?'是':'否']));
  }else{
    const v=results[focus];
    const side=x=>x.decision_metrics.side;
    const success=x=>x.express.continuous_success;
    const onset=x=>x.sustained;
    const rise=x=>x.rise.continuous_success;
    for(const [name,f,total] of [['4k · 坐稳并表达',success,200],['4k · 指定单侧命中',side,80],
          ['4k · 6 秒两半均命中',onset,100],['4k · 完整起立',rise,200]]){
      kpi(name,f(v),total,'R4 单流 '+f(results[reference])+'　 /　R5 2k '+f(results[second]));
    }
    const q=['wave_r','wave_l','open','nod','shake','clap'];
    notice.append(el('span','','默认比较三个单流版本。'+q.filter(a=>a!=='clap'&&a!=='wave_l'&&a!=='nod').map(a=>
      labels[a]+' '+[reference,second,focus].map(m=>results[m].action[a].continuous_success).join(' → ')).join('，')+'，每项 20 条。'),
                  link('另看 160 条补测 ↗','extra/index.html'));
    columns($('comparison'),'原题 · 自动通过数',[
      ['留坐并表达 / 200',success],['6 秒两半均命中 / 100',onset],
      ['表达时保持地坐 / 200',x=>x.express.floor],['指定单侧 / 80',side],
      ['静止 / 200',x=>x.hold.continuous_success],['起立 / 200',rise],
      ['三项均通过 / 200',x=>x.all_three],['接缝 / 600',x=>x.decision_metrics.seam],
      ['无前缀 / 160',x=>x.decision_metrics.single],['其中日常动作 / 60',x=>x.daily],
      ['原版逐元素复现 / 160',x=>x.decision_metrics.single_equal?'160':'有差异'],
      ['明确留坐 / 200',x=>x.explicit.continuous_success]
    ]);
    const act=add('哪个动作还需要检查','20 道原题。每格第一行是通过数，第二行是最低足点低于零的帧占比和触发足高警报的条数。单击动作名称筛选。','actions');
    const actions=[...q,...Object.keys(v.action).filter(k=>!q.includes(k))];
    columns(act,'动作 · 每项 20 条',actions.map(k=>[button(labels[k],()=>choose(k)),x=>{
      const a=x.action[k],f=a.foot.primary;
      const cell=el('span','',String(a.continuous_success));
      cell.append(el('small','',pct(f.ratio)+' · '+f.warnings+' 警报'));
      return cell;
    }]));
    const faults=add('为什么拍手和起立会失败？','拍手至少出现一次清晰合拢，双腕要足够接近且高度合适。下列按最早未满足的条件计数，自动姿态判据不能识别手掌真实接触。');
    columns(faults,'原题诊断',[
      ['双腕最近距离中位数',(_,m)=>s.form.primary[m].median_closest_cm.toFixed(1)+' cm'],
      ['拍手 · 缺少显著合拢',(_,m)=>s.form.primary[m].clap.motion||0],
      ['拍手 · 双腕间隔过大',(_,m)=>s.form.primary[m].clap.distance||0],
      ['拍手 · 合拢高度不足',(_,m)=>s.form.primary[m].clap.height||0],
      ['起立 · 接缝失败',(_,m)=>s.form.primary[m].rise.seam||0],
      ['起立 · 站稳条件不足',(_,m)=>s.form.primary[m].rise.endpoint||0],
      ['起立 · 中间过程异常',(_,m)=>(s.form.primary[m].rise.mid_height||0)+(s.form.primary[m].rise.vertical_step||0)]
    ]);
    const failed=add('2k 拍手和起立失败回放','此表根据首轮读数追加，单列在预选视频之外。单击题号可对照 4k。');
    table(failed,['原题','任务','2k 未过原因','4k 判定','单流 MP4'],d.failures.map(k=>{
      const r=byId.get(k), v=r.scores[second];
      const why={height:'双腕高度',distance:'双腕距离',motion:'合拢不显著',hit:'坐姿或接缝'};
      const reason=r.action==='clap'?why[s.form.primary[second].rows[r.id].reason]:
        !v.seam_ok?'接缝':!v.success?'站稳':v.middle_frames<4?'中间阶段不足':'骨盆单帧位移';
      return [button(r.id,()=>{if($('target').value==='r4_single'){
        $('target').value=focus;$('target').dispatchEvent(new Event('change'));}jump(k);}),
        labels[r.action],reason,r.scores[focus].continuous_success?'通过':'未过',link('播放 ↗',video(r,1))];
    }));
    const time=add('同一历史的两个时长','原题和互换题按原始编号配对，文本、来源和种子都相同。每行分母为 200。');
    columns(time,'3 秒 / 6 秒 / 两者均过',Object.entries({express:'留坐并表达',hold:'静止',rise:'起立'}).map(
      ([k,label])=>[label,x=>[x.duration['90'][k].continuous_success,x.duration['180'][k].continuous_success,x.both[k]].join(' / ')]));
    columns(add('互换时长的 600 条','通过数按原标准计算。'),'互换时长',[
      ['表达 / 200',x=>x.swap.express.continuous_success],['静止 / 200',x=>x.swap.hold.continuous_success],
      ['起立 / 200',x=>x.swap.rise.continuous_success],['接缝 / 600',x=>x.swap_seam]]);
    const sustain=add('6 秒还能继续做吗？','每项 20 条。前后两半独立判定。最后一列数字还要求整段通过。只证明两半都出现了动作，无法保证节奏自然。');
    columns(sustain,'前半 / 后半 / 整段且两半',q.filter(k=>v.action[k].sustain).map(
      k=>[labels[k],x=>{const a=x.action[k].sustain;return [a.early,a.late,a.both].join(' / ');}]));
    const pairs=[[reference,'pilot'],[second,'base'],[second,'pilot'],[second,reference],[focus,'base'],
                 [focus,'pilot'],[focus,reference],[focus,second]];
    const diff=add('配对改善与不确定性','每格为前者减后者的百分点差及 95% 区间。含零表示现有来源不足以确定改善方向。');
    table(diff,['对照','表达原题','表达 3 秒','表达 6 秒','单侧'],pairs.map(([a,b])=>[
      names[a]+' − '+names[b],...['express','90','180','side'].map(k=>ci(s.interval[a][b][k]))]));
    const foot=add('足部与连续性','原题低零占比按实际帧总数计算。足高警报按整条序列计算。起立通过子集的警报保留实际分母。');
    columns(foot,'足低零帧比例 / 警报条数',[
      ...Object.entries({express:'表达',hold:'静止',rise:'起立'}).map(([k,n])=>[n,x=>{
        const y=x.contact.primary[k];return pct(y.ratio)+' / '+y.warnings;}]),
      ['已通过起立中的警报',x=>x.ground.rise_passed.warning+' / '+x.ground.rise_passed.n],
      ['接缝最大关节位移 P95',x=>(x.p95.seam_joint_m*100).toFixed(2)+' cm'],
      ['接缝角速度 P95',x=>x.p95.seam_deg_s.toFixed(0)+' °/s']]);
    const peaks=add('突然转动发生在哪一帧？','每条原题续写取未来任一关节的最大局部旋转速度。按 600 条计算 P95。740°/s 仅用于排查，未加入打分。题号可跳到最大值所在帧。');
    const jointNames=['骨盆','左髋','右髋','腰椎 1','左膝','右膝','腰椎 2','左踝','右踝','胸椎','左足','右足','颈','左锁骨','右锁骨','头','左肩','右肩','左肘','右肘','左腕','右腕'];
    const order='pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist'.split(' ');
    table(peaks,['版本','P95 (°/s)','超过 740°/s','表达','静止','起立','最大值示例'],models.map(m=>{
      const p=s.form.primary[m].angles;
      const [id,caseData]=p.largest[0];
      const name=jointNames[order.indexOf(caseData.joint)]||caseData.joint;
      return [names[m],p.all.distribution[1].toFixed(1),p.above_740,p.express.high,p.hold.high,p.rise.high,
        button(id+' · '+name,()=>{
          $('target').value=m==='base'||m==='pilot'?'r4_single':m;
          $('target').dispatchEvent(new Event('change'));
          jump('primary_'+id);
          $('frame').value=20+caseData.frame;
          $('frame').dispatchEvent(new Event('input'));
        })];
    }));
    const ab=add('周期引导与坐姿文字','逐次只关一个开关。前两列使用隐式原题，后两列用明确留坐的提示词。数值均为 200 条中留坐并完成动作的条数。');
    table(ab,['单流','关周期引导','开周期引导','保留坐姿文字','分离冗余文字'],[second,focus].map(m=>[
      names[m],s.isolated[m].primary.continuous_success,success(results[m]),s.isolated[m].explicit.continuous_success,
      results[m].explicit.continuous_success]));
    const sideEffects=add('改善来自哪里？','关掉周期引导时，保留同一份学生权重、姿态控制和采样噪声。每项 20 条，6 秒两半命中合计 100 条。');
    table(sideEffects,['动作','2k 关 / 开','4k 关 / 开'],[...q,'sustained'].map(k=>[
      k==='sustained'?'6 秒两半命中':labels[k],...[second,focus].map(m=>{
        const b=s.diagnostics.ablation[m];
        return k==='sustained'?b.without_phase_total+' / '+results[m].sustained:b.primary[k].off+' / '+b.primary[k].on;
      })]));
    const stable=add('同一历史能否反复做对？','每个历史生成 5 次，统计通过 0 到 5 次的历史各有多少段。每列总计 40 段。');
    columns(stable,'命中次数',[0,1,2,3,4,5].map(i=>[i+' / 5',(_,m)=>s.diagnostics.stability[m].seeds_per_history[i]||0]));
    const check=add('沿用前一轮的九项回归检查','时长增益以更早的 R3 为参照。这组门槛没有覆盖复杂顺序、自然度和推理时延。');
    const rules={single:'原版单段',side:'单侧',hold:'静止',rise:'起立',seam:'接缝',gain_90:'3 秒增益',
      gain_180:'6 秒增益',express_warn:'表达足高',passed_rise_warn:'起立足高'};
    table(check,['单流','通过项数','未通过项'],[second,focus].map(m=>{
      const bad=Object.keys(rules).filter(k=>!s.decision[m].checks[k]);
      return [names[m],9-bad.length+' / 9',bad.map(k=>rules[k]).join('、')||'无'];}));
    const spikes=add('训练稳定性','旧系数列仅在相同批次上重算支撑项。梯度为裁剪前的总范数，实际裁剪上限为 1。');
    table(spikes,['区间','支撑项 > 5','按旧系数 > 5','梯度 > 10','触发裁剪','最大梯度'],s.audit.stability.map(
      x=>[x.start+' – '+x.end,x.support_spikes,x.old_gain_spikes,x.norm_spikes,x.clipped,x.norm_stats[3].toFixed(2)]));
    if(window.SPEED){
      const out=$('timing'), speed=window.SPEED;
      const frozen=add('7 个高梯度批次','按抽样记录重放同一批数据，在两份固定权重上求梯度。下表为中位数，未更新参数，无法复原每次训练时的权重。');
      table(frozen,['权重','完整损失','移除局部蒸馏','下降批次','相邻对照完整损失'],[second,focus].map(k=>{
        const p=speed.gradients[k];
        return [names[k],p.high.full.toFixed(3),p.high.without_local.toFixed(3),p.high.lower+' / '+p.high.n,
          p.adjacent.full.toFixed(3)];
      }));
      const cross=add('对换历史与文字后，哪一项影响更大？','4k 追加诊断。原来源和新来源各 2 个起点，每行各测 10 次，均为 6 秒。比较起立时请同时看单帧骨盆最大垂直位移的中位数。仅作解释，没有并入主表。');
      const wording={canonical:'原题起立',rise:'起立改写',right:'原题右挥手',positive:'简短右挥手',
        positive_no_phase:'简短右挥手，关周期引导',no_rise:'右挥手且不起立',no_left:'挥右手，不挥左手'};
      table(cross,['措辞','原来源通过','新来源通过','原来源最大位移','新来源最大位移'],
        Object.entries(wording).map(([k,label])=>{
          const p=speed.cross[k];
          return [label,p.P.hits,p.X.hits,p.P.median_cm.toFixed(1)+' cm',p.X.median_cm.toFixed(1)+' cm'];
        }));
      out.append(el('h3','','生成速度'),el('p','','RTX 4090，批次 1，16 步。离线含实时文本和正向运动学，未缓存。各时长 20 条，展示 P50 / P95，单位毫秒。'));
      const fmt=a=>a.map(v=>v.toFixed(1)).join(' / ');
      table(out,['组别','时长','原版','单流','单流合并 LoRA'],speed.offline.map(r=>
        [names[r.mode],r.n/30+' 秒',fmt(r.base),fmt(r.eager),fmt(r.merged)]));
      out.append(el('h3','','仅捕获支撑和 FK 的复测'),el('p','','补充实验仍用普通执行模式运行主干。合并 LoRA 后，同一批请求交替运行两种方法。每个权重比对 40 个表达请求和 4 个起立或静止预热请求，逐元素验证 201 维输出。'));
      table(out,['组别','时长','合并权重 (ms)','合并并捕获 (ms)','全量相同'],speed.offline.map(r=>{
        const info=speed.support_only[r.mode], c=info.latencies;
        return [names[r.mode],r.n/30+' 秒',fmt(c['eager_'+r.n]),fmt(c['graph_'+r.n]),info.equal+' / 44'];
      }));
      out.append(el('h3','','隔离 HTTP 端到端'),el('p','','每种时长 40 个冷、热配对请求。仅区分文本缓存，关闭整段结果缓存。含本机回环、IPC、解码、GPU 后处理和完整 NPY 响应。进程启动另列。'));
      table(out,['类型','时长','冷 P50 / P95 (ms)','热 P50 / P95 (ms)','进程启动 (s)'],speed.http.map(r=>
        [r.mode==='base'?'Lite 单段':names[r.mode]+' 续写',r.n/30+' 秒',fmt(r.cold),fmt(r.hot),r.start.toFixed(1)]));
      out.append(el('h3','','导出能否接上原始历史？'),
        el('p','','独立复核种子 11 的 40 组三联题，共 120 条。按每 40 条统计表达、静止、起立，接缝共 120 条。比较不同骨架时同步补偿静止骨盆偏移并保留局部旋转。只有同一套骨架的数值可以直接比较。每个版本最后一行只诊断贴地平移，不计入正式成绩。'));
      const variants={offline:'离线原始',raw:'图回放原始',native:'导出木偶骨架',export:'导出转回原骨架',relative:'还原历史高度后'};
      const rows=[];
      for(const key of [second,focus]){
        const v=speed.details[key].check.stats;
        for(const [k,label] of Object.entries(variants)){
          const x=v[k];
          rows.push([names[key]+' · '+label,x.express.continuous_success,x.hold.continuous_success,
            x.rise.continuous_success,x.seam,x.seam_root_cm[1].toFixed(2),x.peak_deg_s[1].toFixed(1)]);
        }
      }
      table(out,['阶段','表达','静止','起立','接缝','根位移 P95 (cm)','峰值角速度 P95 (°/s)'],rows);
      out.append(link('时延与一致性检查 JSON ↓','speed.json'));
      const deliver=$('delivery');
      deliver.hidden=false;
      const online=[];
      const issues=[];
      const clocks=[];
      for(const key of [second,focus]){
        const batch=speed.anchored[key];
        const test=batch.detail.check;
        for(const r of batch.time.slice(0,2))clocks.push([names[key],r.n/30+' 秒',fmt(r.cold),fmt(r.hot)]);
        for(const [k,label] of Object.entries({native:'木偶骨架',normalized:'统一骨架'})){
          const x=test.stats[k];
          online.push([names[key]+' · '+label,x.express.continuous_success,x.hold.continuous_success,
            x.rise.continuous_success,x.seam,x.seam_root_cm[1].toFixed(2),x.over_740,
            [x.express.warning,x.hold.warning,x.rise.warning].join(' / ')]);
        }
        for(const [kind,label] of Object.entries({express:'表达',hold:'静止',rise:'起立',all:'全部'})){
          const x=test.mesh_stats[kind];
          issues.push([names[key]+' · '+label,x.n,pct(x.mesh_low_1/x.frames),pct(x.mesh_low_5/x.frames),
            pct(x.mesh_low_10/x.frames),x.frequent_mesh_low_5,x.future_mesh_min_m[2].toFixed(1)]);
        }
      }
      deliver.append(el('h2','','导出的 NPY 能否直接续写？'),
        el('p','','第二次测试只调整高度原点。使用历史中间十帧恢复原坐标，保持原平滑算法、旋转和骨长。逐条重新读取 HTTP 返回的全部 600 份 NPY。两种骨架共享同一批输出，不能相加。静止、起立、表达各 200 条，接缝 600 条。'),
        el('p','','下表最右列按表达、静止、起立分别统计足高警报。角速度列按整段峰值统计。'));
      table(deliver,['序列','表达','静止','起立','接缝','根位移 P95 (cm)','>740°/s','足高警报'],
            online);
      deliver.append(el('h3','','骨架平稳，网格也在地面上吗？'),
        el('p','','按混元木偶的全部顶点计算未来帧最低点。下穿比例按帧统计，持续下穿按超过 10% 帧低于 −5 cm 的动作条数统计。保留历史的高度也会保留坐姿或转场与木偶体型不匹配造成的穿地。不要用足踝关节得分推断实机接触。'));
      table(deliver,['类型','动作数','低于 −1 cm','低于 −5 cm','低于 −10 cm','持续下穿','最低点中位数 (cm)'],issues);
      deliver.append(el('h3','','下穿来自历史，还是在续写中出现？'),
        el('p','','独立还原全部顶点。每条未来段与同一段未平滑的真实输入历史比较，两者均按保留世界骨盆的木偶骨架重算。新增指输入最低点未低于 −5 cm，未来至少一次低于此线。加深指比历史最低点再低 5 cm 以上，两列可能重叠。'),
        el('p','','最后五列统计低于 −5 cm 的帧，最低顶点按蒙皮权重最大的骨骼粗分部位。手指沿用木偶的默认姿态。每帧只归一类，不能据此识别真实受力接触。'));
      const areas=[];
      for(const key of [second,focus]){
        const p=speed.anchored[key].detail.surface;
        for(const [kind,label] of Object.entries({history:'历史',express:'表达',hold:'静止',rise:'起立',all:'全部续写'})){
          if(kind==='history'&&key!==focus)continue;
          const t=p.stats[kind];
          areas.push([kind==='history'?'历史':names[key]+' · '+label,t.low_clips+' / '+t.n,
            kind==='history'?'—':t.newly_below,kind==='history'?'—':t.deeper,
            ...['hand','arm','foot','leg','trunk_head'].map(k=>t.parts[k]||0)]);
        }
      }
      table(deliver,['类型','曾下穿','新增','加深','手','臂','脚','腿','躯干与头'],areas);
      deliver.append(el('h3','','恢复原坐标后的端到端耗时'),
        el('p','','仅文字缓存区分冷、热。每个时长 40 对独立计时请求，P50 / P95，单位毫秒。'));
      table(deliver,['版本','时长','冷请求','热请求'],clocks);
      deliver.append(el('h3','','4k 导出前后对照'),
        el('p','','左侧为图回放原始结果，中间为整段贴地，右侧为保留历史坐标的实际 NPY。三列都按统一骨架显示。最后一列为真实导出使用的木偶网格最低点，负值代表穿地。'),
        link('导出对照视频清单 ↓','height/videos.csv'));
      table(deliver,['题号','时长','贴地后接缝 (cm)','保持原点接缝 (cm)','最低点 (cm)'],speed.examples.map(r=>[
        link(r.case+' ↗','height/'+r.filename),r.seconds+' 秒',r.stock_cm.toFixed(1),r.anchored_cm.toFixed(1),r.mesh_cm.toFixed(1)]));
      const original=speed.details[focus].check.stats.export;
      const anchored=speed.anchored[focus].detail.check.stats.normalized;
      notice.append(el('span','','主表为原始运动。4k 默认贴地接缝 '+original.seam+'/120，保留原点后同组 '+speed.details[focus].check.stats.relative.seam+'/120。新 NPY 完整复测 '+anchored.seam+'/600。'),
        link('看导出与穿地风险 ↗','#delivery'));
    }
  }
  $('mp4intro').textContent=d.clips.length+' 道预先选定的题，共 '+d.clips.length*d.groups.length+
    ' 个视频。上排正视，下排侧视，橙色表示人物右侧。单击标题进行逐帧回放。';
  for(const k of d.clips){
    const r=byId.get(k), box=el('article');
    box.append(button(r.id+'　'+title(r),()=>jump(k)),el('small','',tags[r.set]+'　/　'+(r.n/30)+' 秒'));
    d.groups.forEach((_,idx)=>box.append(link(gName[idx]+' ↗',video(r,idx))));
    $('clips').append(box);
  }
};

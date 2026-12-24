async () => {
 const root=document.getElementById('lab');
 if(!root||root.dataset.ready)return;
 const D=__PAYLOAD__, $=id=>root.querySelector('#'+id), all=q=>[...root.querySelectorAll(q)];
 const paths={
 match:'M4 4h12a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H9l-5 4V4ZM9 8h4M12 18h5l4 3V10',
 compare:'M5 7h15l-4-4M19 17H4l4 4',chart:'M4 3v17h17M9 15v-4m5 4V5m5 10V8',
 trash:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
 swap:'M8 20V4L3 9m13-5v16l5-5',
 edit:'M12 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7M9 15l1-4L19 2l3 3-9 9-4 1z',
 check:'M5 12l5 5L20 7',cross:'M6 6l12 12M18 6L6 18',
 db:'M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0M4 6v12c0 4 16 4 16 0V6M4 12c0 4 16 4 16 0',
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 case:'M5 3h10l4 4v14H5zM9 11h6m-6 5h6',
 go:'M4 12h16m-6-6 6 6-6 6',clock:'M21 12a9 9 0 1 1-9-9M12 6v6l4 2',
 result:'M21 12a9 9 0 1 1-9-9M8 12l3 3 10-11',
 layers:'M3 8l9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5',
 spark:'M12 3c0 6-3 9-9 9 6 0 9 3 9 9 0-6 3-9 9-9-6 0-9-3-9-9ZM19 2v5m-2.5-2.5h5'
 };
 const icon=(k,s=18)=>`<svg aria-hidden="true" width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[k]}"/></svg>`;
 all('[data-ico]').forEach(el=>el.innerHTML=icon(el.dataset.ico));
 $('device').textContent=D.device+(D.device==='CPU'?' 推理':' · CUDA');
 const names=D.names,keys=Object.keys(names),sel=new Set(keys),pct=x=>(100*x).toFixed(2)+'%',fmt=x=>x.toFixed(4);
 const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
 const headings={match:['中文短文本语义匹配','输入两条金融问句，判断它们是否表达相同或相近的意图。'],compare:['多模型对比','用同一对问句比较各模型的判断，观察交换顺序后结果是否变化。'],insight:['实验结果分析','对比各模型的分类表现，查看混淆矩阵与真实错例。']};
 let page='match',busy=false,ver=0,selected='fusion',split='test',filter='fp',at=0;
 const tag=v=>`<span class="${v?'yes':'no'}">${v?'意图相近':'意图不同'}</span>`;
 const tabs=(query,attr,value)=>all(query).forEach(e=>{const ok=e.dataset[attr]===value;e.classList.toggle('on',ok);e.setAttribute('aria-pressed',ok)});
 function switchPage(p){
   ver++;page=p;tabs('[data-page]','page',p);
   $('title').textContent=headings[p][0];$('sub').textContent=headings[p][1];
   $('work').hidden=p==='insight';$('data').hidden=$('split').hidden=p!=='insight';$('corpus').hidden=p==='insight';
   $('work').classList.toggle('wide',p==='compare');
   $('outcome').hidden=p!=='match';$('models').hidden=$('comparison').hidden=p!=='compare';
   $('meta').textContent=p==='insight'?'划分种子 42 · F1 以意图相近为正类':'仅在本实例推理 · 请勿输入个人敏感信息';
   $('warning').textContent='';setRun();if(p==='insight')analytics();
 }
 function setRun(){
   $('run').disabled=busy;
   $('run').innerHTML=busy?`<i class="spin">${icon('clock')}</i>正在推理，首次加载需要一些时间…`:page==='compare'?icon('compare')+'运行对比 · '+sel.size+' 个模型':icon('spark',19)+'判断语义匹配';
 }
 function chart(r){
   const hit=r.x>=r.t,val=r.x,ang=Math.PI*(1-r.t),dx=Math.cos(ang),dy=Math.sin(ang);
   return `<div class="row"><h2><i>${icon('result',21)}</i>匹配结果</h2><span class="tag">${icon('layers',15)}双模型集成</span></div>
   <div class="meter ${hit?'':'no'}"><svg viewBox="0 0 270 146" role="img" aria-label="匹配得分 ${fmt(val)}">
   <path d="M16 132 A119 119 0 0 1 254 132" fill="none" stroke="#e7eff0" stroke-width="15" stroke-linecap="round"/>
   <path d="M16 132 A119 119 0 0 1 254 132" pathLength="1" fill="none" stroke="currentColor" stroke-width="15" stroke-dasharray="${val} 1" stroke-linecap="round"/>
   <path d="M${135+dx*106} ${132-dy*106}l${dx*26} ${-dy*26}" stroke="white" stroke-width="5"/>
   <path d="M${135+dx*108} ${132-dy*108}l${dx*22} ${-dy*22}" stroke="#20394a" stroke-width="2.2" stroke-linecap="round"><title>阈值 ${fmt(r.t)}</title></path>
   </svg><div class="digits"><small>匹配得分</small><strong>${fmt(val)}</strong></div></div>
   <div class="verdict ${hit?'':'no'}">${hit?'意图相近':'意图不同'}</div>
   <div class="detail">判定阈值 <b>${fmt(r.t)}</b>　·　双向推理 <b>${r.ms.toFixed(1)} ms</b></div>
   <div class="scores"><div><span>集成明细</span><span>A → B</span><span>B → A</span></div>
   ${r.parts.map((e,i)=>`<div><span><b class="${i?'blue':''}"></b>${i?'MacBERT':'BERT'} · 优化</span><span>${fmt(e.x)}</span><span>${fmt(e.y)}</span></div>`).join('')}
   <p class="note">四个得分取平均，达到阈值即判为意图相近。</p></div>`;
 }
 const table=(h,rows)=>`<div class="scroll"><table><thead><tr>${h.map(s=>'<th>'+s+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
 const empty=(s,h)=>`<div class="empty"><i>${icon('match',26)}</i><h3>${s}</h3><p>${h}</p></div>`;
 function compare(obj){
    const list=Object.entries(obj),flips=list.filter(([k,v])=>(v.x>=v.t)!==(v.y>=v.t)).length;
    return `<div class="row"><h2><i>${icon('compare')}</i>对比结果</h2><span class="tag">${flips} / ${list.length} 个模型发生翻转</span></div>`+
    table(['模型','正序判断','逆序判断','一致性','正序分数','逆序分数','阈值','双向耗时'],list.map(([k,v])=>[names[k],tag(v.x>=v.t),tag(v.y>=v.t),(v.x>=v.t)===(v.y>=v.t)?'一致':'<span class="no">翻转</span>',fmt(v.x),fmt(v.y),fmt(v.t),v.ms.toFixed(1)+' ms']))+
    '<p class="note">分数按各自阈值解读。SVM 使用决策值，其他模型使用正类得分。耗时不含首次加载，集成耗时为两个成员的耗时之和。</p>';
 }
 function counts(){
   const a=$('qa').value,b=$('qb').value;
   $('ca').textContent=a.length+' / 120';$('cb').textContent=b.length+' / 120';
   let idx=D.examples.findIndex(x=>x[0]===a&&x[1]===b);
   tabs('[data-sample]','sample',String(idx));
 }
 function clearResult(){
    ver++;counts();$('warning').textContent='';
    $('outcome').innerHTML=empty('等待判断','填写两条问句后，点击「判断语义匹配」。');
    $('comparison').innerHTML=empty('等待对比','勾选模型后运行对比。');
 }
 function fill(a,b){$('qa').value=a;$('qb').value=b;clearResult()}
 function pick(){
    $('choices').innerHTML=keys.map(k=>`<button data-pick="${k}" aria-pressed="${sel.has(k)}" class="${sel.has(k)?'on':''}">${sel.has(k)?icon('check',14):''}${names[k]}</button>`).join('');
    $('chosen').textContent=sel.size+' / 8';$('choose').textContent=sel.size===8?'取消全选':'全选';
    $('comparison').innerHTML=empty('等待对比','勾选模型后运行对比。');setRun();
 }
 async function api(req){
    const url=new URL('gradio_api/call/match',location.href).href;
    const response=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data:[JSON.stringify(req)]})});
    if(!response.ok)throw Error('服务暂不可用，请检查连接。');
    const {event_id}=await response.json();
    if(!event_id)throw Error('未能建立推理任务。');
    const reply=await fetch(url+'/'+event_id,{signal:AbortSignal.timeout(180000)});
    const stream=await reply.text();
    const result=stream.split(/\r?\n\r?\n/).find(item=>item.includes('event: complete'));
    if(!result)throw Error('推理未完成，请检查服务器日志。');
    const out=JSON.parse(result.split('data: ')[1])[0];
    if(out.error)throw Error(out.error);
    return out.results;
 }
 async function run(){
    if(busy)return;
    const a=$('qa').value.trim(),b=$('qb').value.trim(),chosen=page==='match'?['fusion']:keys.filter(k=>sel.has(k));
    if(!a||!b||!chosen.length){$('warning').textContent=!a||!b?'请填写两条问句。':'请至少选择一个模型。';return}
    const id=++ver;busy=true;setRun();$('warning').textContent='';
    const target=page==='match'?$('outcome'):$('comparison');
    target.innerHTML=empty('正在分析','首次推理需要加载模型，请稍候。');
    try{
        const res=await api({a,b,keys:chosen});
        if(id!==ver){target.innerHTML=empty('输入或页面已切换','请重新运行。');return}
        target.innerHTML=page==='match'?chart(res.fusion):compare(res);
        if(target.getBoundingClientRect().top>innerHeight*.73)target.scrollIntoView({behavior:'smooth',block:'start'});
    }catch(e){if(id===ver)$('warning').textContent=e.message;target.innerHTML=empty('暂未取得结果','请稍后重试。')}
    finally{busy=false;setRun()}
 }
 const fields={f1:'正类 F1',accuracy:'准确率',precision:'精确率',recall:'召回率',flip_rate:'翻转率',both_correct:'双向正确率'};
 const groups={fp:'误报',fn:'漏报',flip:'换序翻转',tp:'正确正例',tn:'正确负例'};
 const rec=()=>D.reports[split].models[selected];
 function analytics(){
    tabs('[data-split]','split',split);
    const d=D.reports[split],m=rec(),f=$('metric').value;
    $('model').value=selected;
    const stats=[['当前模型',names[selected]],...Object.keys(fields).slice(0,5).map(k=>[fields[k],pct(m[k])])];
    $('stats').innerHTML=stats.map(([h,v])=>`<div><small>${h}</small><strong>${v}</strong></div>`).join('');
    $('bars').innerHTML=[...keys].sort((a,b)=>(d.models[b][f]-d.models[a][f])*(f==='flip_rate'?-1:1)).map(k=>`<button data-bar="${k}" class="bar ${selected===k?'on':''}" aria-pressed="${selected===k}"><span>${names[k]}</span><span class="track"><span style="width:${pct(d.models[k][f])}"></span></span><span>${pct(d.models[k][f])}</span></button>`).join('');
    $('tip').textContent='点击模型查看下方案例。'+(f==='flip_rate'?'翻转率越低，换序后的判断越稳定。':'按'+fields[f]+'从高到低排列。');
    const cell=(k,v,ok)=>`<div class="cell ${ok?'hit':''}"><strong>${v.toLocaleString()}</strong>${k}</div>`;
    $('matrix').innerHTML=`<div class="matrix"><span></span><span>预测不同</span><span>预测相近</span><span>实际不同</span>${cell('正确负例',m.tn,true)}${cell('误报',m.fp,false)}<span>实际相近</span>${cell('漏报',m.fn,false)}${cell('正确正例',m.tp,true)}</div>
      <p class="note">共 ${d.n.toLocaleString()} 对，正确 ${(m.tp+m.tn).toLocaleString()} 对，误判 ${m.fp+m.fn} 对。判定阈值 ${fmt(m.threshold)}。</p>
      <p class="note">${selected==='fusion'?'集成取正反两种顺序的平均分，因此交换输入不改变预测。':'翻转率表示交换问句后预测改变的比例。'}</p>`;
    $('all').innerHTML=table(['模型',...Object.values(fields),'阈值'],keys.map(k=>[k===selected?'<span class="yes">'+names[k]+'</span>':names[k],...Object.keys(fields).map(i=>pct(d.models[k][i])),fmt(d.models[k].threshold)]))+
      '<p class="note">原五组保留各自实验阈值，Qwen 使用固定 0.5。优化组和集成按验证集准确率与正类 F1 的等权平均选阈值。测试集从有标签训练数据中独立留出。</p>';
    $('caseModel').textContent=names[selected];
    cases();
 }
 function cases(){
    const m=rec(),arr=m.cases[filter];
    $('filters').innerHTML=Object.entries(groups).map(([k,n])=>`<button data-filter="${k}" aria-pressed="${k===filter}" class="${k===filter?'on':''}">${n} · ${k==='flip'?Math.round(D.reports[split].n*m.flip_rate):m[k]}</button>`).join('');
    if(!arr.length){$('case').innerHTML=empty('没有可展示的案例','此分类没有记录或可展示的短问句。');return}
    const [id,a,b,y,p,q,s]=arr[at];
    $('case').innerHTML=`<div class="casebody"><div><span>A</span>${esc(a)}</div><div><span>B</span>${esc(b)}</div>
       <div class="line"><div>真实　${tag(y)}</div><div>正序　${tag(p)}</div><div>逆序　${tag(q)}</div><div>正序得分　${fmt(s)}</div></div></div>
       <div class="pager"><small>${esc(id)}　·　节选 ${at+1} / ${arr.length}</small><div class="line"><button class="soft" id="prev">上一条</button><button class="soft" id="next">下一条</button><button class="link" id="reuse">带入对比 ${icon('go',16)}</button></div></div>`;
 }
 $('samples').innerHTML=['同义改写','相反操作','对象不同','口语表达'].map((s,i)=>`<button data-sample="${i}">${s}</button>`).join('');
 $('metric').innerHTML=Object.entries(fields).map(([v,l])=>`<option value="${v}">${l}</option>`).join('');
 $('model').innerHTML=keys.map(k=>`<option value="${k}">${names[k]}</option>`).join('');
 $('model').onchange=()=>{selected=$('model').value;at=0;analytics()};
 $('metric').onchange=analytics;
 root.addEventListener('click',e=>{
    const b=e.target.closest('button');if(!b)return;e.preventDefault();
    const d=b.dataset;
    if(d.page){switchPage(d.page);return}
    if(d.split){split=d.split;at=0;analytics();return}
    if(d.bar){selected=d.bar;at=0;analytics();return}
    if(d.filter){filter=d.filter;at=0;cases();return}
    if(d.sample!=null){fill(...D.examples[+d.sample]);if(!busy)run();return}
    if(d.pick){ver++;if(sel.has(d.pick))sel.delete(d.pick);else sel.add(d.pick);pick();return}
    switch(b.id){
    case 'choose':ver++;if(sel.size===keys.length)sel.clear();else keys.forEach(k=>sel.add(k));pick();break;
    case 'clear':fill('','');$('qa').focus();break;
    case 'swap':fill($('qb').value,$('qa').value);if(!busy&&$('qa').value&&$('qb').value)run();break;
    case 'run':run();break;
    case 'prev':case 'next':{const n=rec().cases[filter].length;at=(at+n+(b.id==='next'?1:-1))%n;cases();break}
    case 'reuse':{const c=rec().cases[filter][at];fill(c[1],c[2]);sel.add(selected);switchPage('compare');pick();window.scrollTo(0,0);break}
    }
 });
 for(const id of ['qa','qb']){
   $(id).addEventListener('input',clearResult);
   $(id).addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();run()}});
 }
 fill(...D.examples[0]);pick();switchPage('match');$('outcome').innerHTML=chart(D.initial.fusion);
 root.dataset.ready='yes';
}
// Added after inference only when the user supplies an aligned reference CSV.
// All row numbers are bound to the frozen draft. An edit never changes a test score.
const audit = (() => {
  const payload = data.audit, reference = payload?.reference || []
  const empty = {reference, refresh(){}, enabled:()=>false, color:()=>null,
                 hit:()=>false, aim:()=>{}, byRef:()=>false}
  if(!payload) return empty

  const labels = {paired:'Matched', missed:'Missing', extra:'Extra', edited:'Edited'}
  const colors = {paired:'#72e2c2', missed:'#ffd28e', extra:'#ff8e98', edited:'#92baff'}
  const ink = {paired:'#11644f', missed:'#a05a00', extra:'#a6233b', edited:'#205ea7'}
  let pass='', rows=[], byRef=new Map(), byDetection=new Map(), shown=[], current
  let statuses=[], sourceIndices=new Map()
  const enabled=()=>$('differences').checked
  const describe=n=>n.part+' '+pitch(n.midi)+' · '+n.start.toFixed(3)+'–'+n.end.toFixed(3)+' s'
  const idOf=row=>row.r!=null?'r'+row.r:'d'+row.d
  const frozen=row=>row.d==null?null:prediction[run][row.d]
  const label=row=>row.r==null?null:reference[row.r]
  const anchor=row=>label(row)||frozen(row)

  $('audit').hidden=false
  $('mode').add(new Option('Reference notes','Reference notes'))

  function prepare(){
    pass=run
    const h=payload.methods[run]
    byRef=new Map(h.pairs)
    byDetection=new Map(h.pairs.map(([r,d])=>[d,r]))
    rows=reference.map((n,r)=>({r,d:byRef.get(r),status:byRef.has(r)?'paired':'missed'}))
    prediction[run].forEach((n,d)=>{if(!byDetection.has(d))rows.push({d,status:'extra'})})
    rows.sort((a,b)=>anchor(a).start-anchor(b).start)
    $('auditSummary').textContent='Strict F1 '+h.F1.toFixed(2)+'% · '+h.correct+' / '+h.reference+
      ' matched · '+h.missed+' missing · '+h.false_positive+' extra'
    showList()
  }
  function showList(){
    const filter=$('auditFilter').value
    shown=rows.filter(row=>filter==='all'||(filter==='errors'?row.status!=='paired':row.status===filter))
    if(!shown.length&&filter==='errors'&&rows.every(row=>row.status==='paired')){
      $('auditFilter').value='all'
      shown=rows
    }
    $('issues').replaceChildren(...shown.map(row=>
      new Option(labels[row.status]+' · '+describe(anchor(row)),idOf(row))))
    for(const id of ['issues','auditPrev','auditNext'])$(id).disabled=!shown.length
    current=shown[0]
    explain()
  }
  function explain(){
    const button=$('adopt')
    button.disabled=true
    button.textContent='Use reference'
    if(!current){
      $('detail').textContent='No notes in this group.'
      return
    }
    const r=label(current), d=frozen(current), i=sourceIndices.get(current.d)
    $('detail').textContent=(r?'Reference '+describe(r):'No paired reference')+
        '  /  '+(d?'Draft '+describe(d):'No paired detection')
    if(!d){
      button.textContent='Add reference note'
      button.disabled=ns.some(n=>n.part===r.part&&n.midi===r.midi&&Math.abs(n.start-r.start)<.00001)
    }else if(!r){
      button.textContent='Remove extra'
      button.disabled=i==null
    }else{
      button.textContent='Use reference timing'
      button.disabled=i==null||key(r)===key(d)||ns.some((n,j)=>j!==i&&key(n)===key(r))
    }
  }
  function refresh(){
    if(pass!==run)prepare()
    const ids=new Map()
    prediction[run].forEach((n,i)=>{
      if(!ids.has(key(n)))ids.set(key(n),[])
      ids.get(key(n)).push(i)
    })
    sourceIndices=new Map()
    statuses=ns.map((n,i)=>{
      const j=ids.get(key(n))?.shift()
      if(j==null)return 'edited'
      sourceIndices.set(j,i)
      return byDetection.has(j)?'paired':'extra'
    })
    explain()
  }
  function go(){
    current=shown[$('issues').selectedIndex]
    explain()
    if(!current)return
    stop()
    const n=anchor(current)
    if($('solo').value&&$('solo').value!==n.part){
      $('solo').value=''
      build(-1)
    }
    const i=sourceIndices.get(current.d)
    choose(i??-1,false)
    a=clamp(n.start-width()*.35,0,total-width())
    seek(n.start)
    if(i==null){
      $('queue').selectedIndex=-1
      $('voice').value=n.part
      $('pitch').value=n.midi
      $('start').value=n.start
      $('end').value=n.end
    }
    notify(labels[current.status]+' · '+describe(n))
  }
  function aim(r){
    const id='r'+r
    if(!shown.some(row=>idOf(row)===id)){
      $('auditFilter').value='all'
      showList()
    }
    $('issues').value=id
    go()
  }
  function next(offset){
    if(!shown.length)return
    const q=$('issues')
    q.selectedIndex=(q.selectedIndex+offset+shown.length)%shown.length
    go()
  }
  $('auditPrev').onclick=()=>next(-1)
  $('auditNext').onclick=()=>next(1)
  $('auditFilter').onchange=()=>{showList();go()}
  $('issues').onchange=go
  $('issues').onkeydown=e=>{if(e.key==='Enter')go()}
  $('locate').onclick=go
  $('adopt').onclick=()=>{
    if(!current||$('adopt').disabled)return
    const n=label(current), i=sourceIndices.get(current.d)
    const updated=ns.filter((_,j)=>j!==i)
    if(n)updated.push(n)
    commit(updated,n)
    seek(anchor(current).start)
    notify('Edited locally · Frozen scores are unchanged.')
  }
  $('playCheck').onclick=()=>{
    if(playing){stop();return}
    if(current)go()
    play([0,1,6],true)
  }
  $('differences').onchange=draw
  function color(i,isSheet=false,isRef=false){
    if(!enabled())return null
    const state=isRef?(byRef.has(i)?'paired':'missed'):statuses[i]||'edited'
    return (isSheet?ink:colors)[state]
  }
  return {reference,refresh,enabled,color,aim,hit:i=>current?.r===i,byRef:i=>byRef.has(i)}
})()

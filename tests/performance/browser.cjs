// End-to-end smoke test with real Chromium and a real loopback server.
// Run after ./velashot test commandsperformance commandsmocap, with Playwright available.
const assert = require('node:assert/strict')
const {spawn,execFileSync} = require('node:child_process')
const os = require('node:os')
const fs = require('node:fs')
const path = require('node:path')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright')

const root = path.resolve(__dirname, '../..')
const output = name => {
  const parent = path.join(root, '.build/test', name)
  const folder = fs.readdirSync(parent).find(f=>/^made\.\d+$/.test(f))
  assert(folder, 'run ./velashot test ' + name)
  return path.join(parent, folder)
}
const takes = process.argv[2] || path.join(output('commandsperformance'), 'takes')
const capture = process.argv[3] || path.join(output('commandsmocap'), 'swing50')
const url = folder => pathToFileURL(path.resolve(folder, 'index.html')).href
function serverURL(server) {
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error('studio startup timed out')),30000)
    server.once('error',reject)
    server.once('exit',code=>{clearTimeout(timer);reject(Error('studio exited '+code))})
    server.stdout.once('data',data=>{clearTimeout(timer);resolve(data.toString().trim())})
  })
}

async function main(){
  const browser = await chromium.launch({channel:process.env.CHROME_CHANNEL||'chrome', args:['--enable-unsafe-swiftshader']})
  let studio
  try {
    const page=await browser.newPage({viewport:{width:1280,height:840}})
    const errors=[]
    page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)})
    page.on('request',r=>{if(!/^(file:|blob:|data:|http:\/\/127\.0\.0\.1:)/.test(r.url()))errors.push(r.url())})
    const text=id=>page.locator('#'+id).innerText()
    const click=id=>page.locator('#'+id).click()
    const wait=(id,value)=>page.waitForFunction(([id,value])=>document.getElementById(id).textContent===value,[id,value])
    const shot=async name=>{
      if(process.env.VIEWER_SHOTS)await page.screenshot({path:path.join(process.env.VIEWER_SHOTS,name+'.png'),fullPage:true})
    }

    await page.goto(url(takes))
    await wait('mode','Baked')
    assert.equal(await page.locator('#takes button').count(),5)
    assert(await page.locator('#mass_kg').isDisabled())
    assert(await page.locator('#apply').isHidden())
    await page.waitForFunction(()=>parseFloat(document.getElementById('stamp').innerText)>.05)
    await click('peak')
    await wait('play','Play')
    await page.locator('#graph').focus()
    const before=await text('stamp')
    await page.keyboard.press('ArrowRight')
    await page.waitForFunction(before=>document.getElementById('stamp').innerText!==before,before)
    await click('skeleton')
    await click('balance')
    await click('compare')
    await page.getByRole('button',{name:'Heavy',exact:true}).click()
    await wait('title','Heavy')
    assert.equal(await page.locator('#compare').getAttribute('aria-pressed'),'true')
    const [download]=await Promise.all([page.waitForEvent('download'),click('save')])
    assert.deepEqual(fs.readFileSync(await download.path()),fs.readFileSync(path.join(takes,'heavy.glb')))
    await shot('offline')
    await page.setViewportSize({width:390,height:844})
    await shot('mobile')
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    await page.setViewportSize({width:1280,height:840})
    // A changed carry keeps the original box and contact intervals. The
    // verifier samples the edited model at keys and between keys.
    await page.locator('#cast summary').click()
    await page.selectOption('#character',{label:'Scout'})
    await click('director')
    await page.locator('#motion summary').click()
    await page.fill('#scrub','45')
    await page.waitForFunction(()=>document.querySelector('#keyframe').textContent==='45')
    await page.fill('#yaw','22')
    await page.waitForFunction(()=>document.querySelector('#keyframe').textContent==='◆ 45')
    await shot('directed')
    const edited=fs.mkdtempSync(path.join(os.tmpdir(),'velashot-carry.'))
    try{
      for(const id of ['save','saveMotion']){
        const [file]=await Promise.all([page.waitForEvent('download',{timeout:5000}),click(id)])
        await file.saveAs(path.join(edited,file.suggestedFilename()))
      }
      const result=execFileSync(path.join(root,'velashot'),['performance','verify',edited])
      assert(JSON.parse(result).ok)
    }finally{fs.rmSync(edited,{recursive:true,force:true})}
    await page.goto(url(capture))
    await wait('mode','Replay')
    await page.waitForFunction(()=>document.getElementById('source').innerText.length>0)
    assert.match(await text('title'),/Motion capture/)
    assert.equal(await page.locator('#curve option').count(),3)
    await page.selectOption('#curve','left')
    await click('peak')
    await wait('play','Play')
    await shot('capture')

    studio=spawn(path.join(root,'velashot'),['performance','studio',takes],{stdio:['ignore','pipe','inherit']})
    const origin=await serverURL(studio)
    assert.match(origin,/^http:\/\/127\.0\.0\.1:\d+\/$/)
    await page.goto(origin)
    await wait('mode','Live')
    await page.locator('#mass_kg').fill('12')
    await click('apply')
    await wait('title','Custom')
    assert.match(await text('caption'),/^12 kg/)
    assert.equal(await page.locator('#takes button').count(),6)
    const [direction]=await Promise.all([page.waitForEvent('download'),click('direction')])
    const spec=JSON.parse(fs.readFileSync(await direction.path()))
    assert.equal(spec.mass_kg,12)
    await shot('studio')
    assert.deepEqual(errors,[])
    console.log('Offline playback, direct capture, live direction and exports passed')
  }finally{
    studio?.kill()
    await browser.close()
  }
}
main().catch(error=>{console.error(error);process.exitCode=1})

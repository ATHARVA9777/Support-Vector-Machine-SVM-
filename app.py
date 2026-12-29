import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
with open(Path(__file__).with_name("SVMmodel.pkl"), "rb") as f:
    model = pickle.load(f)

# Allowed (min, max) for each input. Category codes assume alphabetical label encoding.
LIMITS = {
    "Gender": (0, 1), "Married": (0, 1), "Dependents": (0, 3), "Education": (0, 1),
    "Self_Employed": (0, 1), "ApplicantIncome": (0, 100000),
    "CoapplicantIncome": (0, 50000), "LoanAmount": (1, 1000),
    "Loan_Amount_Term": (12, 480), "Credit_History": (0, 1), "Property_Area": (0, 2),
}


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    row = {"Loan_ID": 306}  # the model was trained with the ID column, so send a mid value
    for name, (low, high) in LIMITS.items():
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Enter a number for {name}."), 400
        if not low <= value <= high:
            return jsonify(error=f"{name} must be between {low} and {high}."), 400
        row[name] = value
    X = pd.DataFrame([row])[list(model.feature_names_in_)]
    return jsonify(approved=bool(model.predict(X)[0] == 1),
                   score=float(model.decision_function(X)[0]))


@app.get("/")
def home():
    return PAGE


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Loan Prism</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;min-height:100vh;color:#f4f2ff;font-family:Sora,sans-serif;
 background:radial-gradient(circle at 15% 10%,#5b2bd9,transparent 45%),radial-gradient(circle at 90% 80%,#0b8f9c,transparent 45%),#120a33}
main{max-width:1100px;margin:auto;padding:32px 18px;display:grid;gap:32px;grid-template-columns:repeat(auto-fit,minmax(310px,1fr))}
h1{font-size:2.6rem;margin:0}
.stage{position:sticky;top:0;align-self:start;text-align:center}
canvas{width:100%;height:360px;display:block}
.panel{background:#ffffff14;border:1px solid #ffffff30;border-radius:24px;padding:24px;backdrop-filter:blur(14px)}
.row{margin-bottom:16px}label{display:block;margin-bottom:6px}
.seg{display:flex;gap:6px}
button{flex:1;font:inherit;color:inherit;padding:9px;border:1px solid #ffffff35;border-radius:10px;background:none;cursor:pointer}
button[aria-pressed=true]{background:linear-gradient(120deg,#ff5fa2,#ffb347);color:#1b0c30;font-weight:600}
input{width:100%;accent-color:#ff7ab0}
output{float:right;font-weight:600}
.verdict{font-size:2rem;font-weight:800;min-height:2.6rem}
:focus-visible{outline:3px solid #ffd166}
</style></head><body><div id="root"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/react/18.3.1/umd/react.production.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/react-dom/18.3.1/umd/react-dom.production.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/babel-standalone/7.26.4/babel.min.js"></script>
<script type="text/babel">
const {useState,useEffect,useRef}=React;

function Prism({result}){
  const ref=useRef(), color=useRef("#b69cff");
  color.current=!result?"#b69cff":result.approved?"#3dffb0":"#ff4d6d";
  useEffect(()=>{
    let frame;
    try{
      const c=ref.current, r=new THREE.WebGLRenderer({canvas:c,alpha:true,antialias:true});
      const scene=new THREE.Scene(), cam=new THREE.PerspectiveCamera(45,1,.1,100);
      cam.position.z=6;
      const mat=new THREE.MeshStandardMaterial({metalness:.5,roughness:.25,flatShading:true});
      const gem=new THREE.Mesh(new THREE.IcosahedronGeometry(1.5,0),mat);
      const ring=new THREE.Mesh(new THREE.TorusGeometry(2.3,.04,8,90),new THREE.MeshBasicMaterial());
      const light=new THREE.DirectionalLight(0xffffff,1); light.position.set(2,3,4);
      scene.add(gem,ring,light,new THREE.AmbientLight(0x8877ff,.6));
      let mx=0,my=0;
      const move=e=>{mx=e.clientX/innerWidth-.5;my=e.clientY/innerHeight-.5};
      addEventListener("pointermove",move);
      const calm=matchMedia("(prefers-reduced-motion: reduce)").matches;
      const draw=t=>{
        r.setSize(c.clientWidth,c.clientHeight,false);
        cam.aspect=c.clientWidth/c.clientHeight; cam.updateProjectionMatrix();
        const s=calm?0:t/1000;
        gem.rotation.set(s*.3+my*2,s*.5+mx*2,0);
        ring.rotation.set(1.2+my,mx+s*.2,0);
        mat.color.lerp(new THREE.Color(color.current),.06);
        ring.material.color.copy(mat.color);
        r.render(scene,cam); frame=requestAnimationFrame(draw);
      };
      frame=requestAnimationFrame(draw);
    }catch(e){ref.current.style.display="none"}
  },[]);
  return <canvas ref={ref} aria-hidden="true"/>;
}

const CHOICES=[
 ["Gender","Gender",["Female","Male"]],["Married","Married",["No","Yes"]],
 ["Dependents","Dependents",["0","1","2","3+"]],["Education","Education",["Graduate","Not graduate"]],
 ["Self_Employed","Self-employed",["No","Yes"]],["Credit_History","Credit history",["Poor or none","Good"]],
 ["Property_Area","Property area",["Rural","Semiurban","Urban"]]];
const SLIDERS=[
 ["ApplicantIncome","Monthly income",0,81000,100],["CoapplicantIncome","Co-applicant income",0,42000,100],
 ["LoanAmount","Loan amount (thousands)",17,700,1],["Loan_Amount_Term","Term (months)",12,480,12]];

function App(){
  const [v,setV]=useState({Gender:1,Married:1,Dependents:0,Education:0,Self_Employed:0,Credit_History:1,
    Property_Area:1,ApplicantIncome:5000,CoapplicantIncome:1500,LoanAmount:130,Loan_Amount_Term:360});
  const [result,setResult]=useState(null),[error,setError]=useState("");
  const set=(k,x)=>setV(o=>({...o,[k]:x}));
  useEffect(()=>{
    const stop=new AbortController();
    setResult(null); setError("");
    const timer=setTimeout(async()=>{
      try{
        const res=await fetch("/predict",{method:"POST",signal:stop.signal,
          headers:{"Content-Type":"application/json"},body:JSON.stringify(v)});
        const d=await res.json();
        res.ok?setResult(d):setError(d.error);
      }catch(e){if(e.name!=="AbortError")setError("Could not reach the server. Change a value to retry.")}
    },250);
    return ()=>{clearTimeout(timer);stop.abort()};
  },[v]);
  return <main>
    <section className="stage">
      <h1>Loan Prism</h1>
      <p>Adjust the details and watch the prediction update live.</p>
      <Prism result={result}/>
      <div className="verdict" role="status">{error||(!result?"Checking…":result.approved?"Likely approved":"Likely rejected")}</div>
      {result&&<p>Model score: {result.score.toFixed(3)} (above 0 means approved)</p>}
    </section>
    <section className="panel">
      {CHOICES.map(([k,label,opts])=><div className="row" key={k}><label>{label}</label>
        <div className="seg" role="group" aria-label={label}>{opts.map((o,i)=>
          <button key={o} aria-pressed={v[k]===i} onClick={()=>set(k,i)}>{o}</button>)}</div></div>)}
      {SLIDERS.map(([k,label,min,max,step])=><div className="row" key={k}>
        <label htmlFor={k}>{label}<output>{v[k].toLocaleString()}</output></label>
        <input id={k} type="range" min={min} max={max} step={step} value={v[k]} onChange={e=>set(k,+e.target.value)}/></div>)}
    </section>
  </main>;
}
ReactDOM.createRoot(document.getElementById("root")).render(<App/>);
</script></body></html>'''

if __name__ == "__main__":
    app.run(debug=False)
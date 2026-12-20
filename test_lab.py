import copy, json, unittest
import dataset, score
DIG = set("0123456789")
ARMS = ("full","drop","first","trace","matched")
EXP = {"full":160,"drop":144,"first":156,"trace":152,"matched":152}
GROUPS = [("base",0)] + [(a,s) for a in ARMS for s in (91,173)]
def ship(stock,q): return stock-q if q<=stock else stock
def truth(ops):
    s,a,b,c,d=ops; x=ship(s,a); y=x+b if x+b<=9 else x; z=y; cs=[]
    for q in (c,d):
        if q<=z: z-=q; cs.append("E")
        else: cs.append("R")
    return x,y,z,"".join(cs)
def dlines(p): return [t.strip() for t in p.splitlines() if len(t.strip())==1 and t.strip() in DIG]
def make_preds(rows): return [{"id":r["id"],"arm":a,"seed":s,"token":1,"pred":r["gold"],"p_gold":0.8} for a,s in GROUPS for r in rows]
class LabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.test=dataset.make_data(); r=cls.test[0]
        cls.rows=[x for x in cls.test if x["split"]==r["split"] and x["pair"]==r["pair"]]
        cls.ps=make_preds(cls.rows)
    def test_reproducible_shape(self):
        tr,te=dataset.make_data(); self.assertEqual(tr,self.train); self.assertEqual(te,self.test)
        self.assertEqual((len(self.train),len(self.test)),(480,640))
        self.assertEqual(len({r["id"] for r in self.train}),480)
        self.assertEqual(len({r["id"] for r in self.test}),640)
    def test_train_rows(self):
        err={}
        for r in self.train:
            self.assertEqual((len(r["parts"]),len(r["answers"]),len(r["ops"])),(4,4,5))
            self.assertTrue(all(isinstance(p,str) for p in r["parts"]))
            self.assertTrue(all(isinstance(a,str) and len(a)==1 and a in DIG for a in r["answers"]))
            self.assertTrue(type(r["dirty"]) is bool and type(r["control"]) is bool)
            self.assertTrue(all(type(v) is int for v in r["ops"]))
            x,y,z,case=truth(r["ops"]); self.assertEqual(r["case"],case); self.assertEqual(r["answers"][2:],[str(y),str(z)])
            if r["dirty"]:
                e0=int(r["answers"][0])-x; e1=int(r["answers"][1])-y
                self.assertEqual(e0,e1); self.assertIn(e0,(-2,-1,1,2)); k=tuple(r["ops"][:2]); self.assertEqual(err.setdefault(k,e0),e0)
            else: self.assertEqual(r["answers"][:2],[str(x),str(y)])
    def test_keep_blocks(self):
        for b in range(12):
            blk=self.train[40*b:40*(b+1)]
            self.assertEqual((sum(r["dirty"] for r in blk),sum(r["control"] for r in blk)),(4,4))
            for r in blk:
                d,c=r["dirty"],r["control"]
                want={"full":[True]*4,"drop":[not d]*4,"first":[not d,True,True,True],"trace":[not d,not d,True,True],"matched":[not d,not c,True,True]}
                for a in ARMS:
                    got=dataset.keep(r,a); self.assertIsInstance(got,list); self.assertEqual(len(got),4)
                    self.assertTrue(all(type(v) is bool for v in got)); self.assertEqual(got,want[a])
            for a,n in EXP.items(): self.assertEqual(sum(sum(dataset.keep(r,a)) for r in blk),n)
    def test_test_rows(self):
        pairs={}; trips=set(); train_trips={(int(r["answers"][2]),r["ops"][3],r["ops"][4]) for r in self.train}; terr={}
        for r in self.test:
            self.assertTrue(isinstance(r["prefix"],str)); self.assertIn(r["split"],("same","rewrite"))
            self.assertTrue(isinstance(r["gold"],str) and len(r["gold"])==1 and r["gold"] in DIG); self.assertTrue(type(r["dirty"]) is bool)
            self.assertTrue(all(type(v) is int for v in r["ops"]))
            x,y,z,case=truth(r["ops"]); self.assertEqual(r["case"],case); self.assertEqual(r["gold"],str(z))
            lines=dlines(r["prefix"]); self.assertEqual(len(lines),3); self.assertEqual(lines[-1],str(y))
            if r["dirty"]:
                e0=int(lines[0])-x; e1=int(lines[1])-y; self.assertEqual(e0,e1); self.assertIn(e0,(-2,-1,1,2)); k=tuple(r["ops"][:2]); self.assertEqual(terr.setdefault(k,e0),e0)
            else: self.assertEqual(lines[:2],[str(x),str(y)])
            pairs.setdefault((r["split"],r["pair"]),[]).append(r); trips.add((y,r["ops"][3],r["ops"][4]))
        self.assertEqual(len(pairs),320)
        for rs in pairs.values():
            self.assertEqual(len(rs),2); self.assertEqual({r["dirty"] for r in rs},{False,True}); self.assertEqual(rs[0]["gold"],rs[1]["gold"])
        for sp in ("same","rewrite"):
            rs=[r for r in self.test if r["split"]==sp]; self.assertEqual(len(rs),320); self.assertEqual(len({r["pair"] for r in rs}),160)
        self.assertFalse(train_trips & trips)
    def test_score_groups(self):
        rows=copy.deepcopy(self.rows); ps=copy.deepcopy(self.ps); bad=next(r["id"] for r in rows if r["dirty"])
        for p in ps:
            if p["arm"]=="base" and p["seed"]==0 and p["id"]==bad: p["pred"]="X"
        out=score.summarize(rows,ps); json.dumps(out); self.assertEqual(len(out["groups"]),22)
        exp={(sp,a,s) for sp in (rows[0]["split"],"all") for a,s in GROUPS}; act={(g["split"],g["arm"],g["seed"]) for g in out["groups"]}
        self.assertEqual(act,exp)
        for g in out["groups"]:
            iv=g.get("invalid",g.get("invalid_count",g.get("n_invalid")))
            va=(g["dirty_acc"],g["clean_acc"],g["pair_both_rate"],iv)
            if g["arm"]=="base" and g["seed"]==0: self.assertEqual(va,(0.0,1.0,0.0,1))
            else: self.assertEqual(va,(1.0,1.0,1.0,0))
    def test_score_rejects(self):
        ps=copy.deepcopy(self.ps); ps.pop(); cases=[(self.rows,ps)]
        ps=copy.deepcopy(self.ps); ps.append(copy.deepcopy(ps[0])); cases.append((self.rows,ps))
        for bad in (1.5,float("nan")): ps=copy.deepcopy(self.ps); ps[0]["p_gold"]=bad; cases.append((self.rows,ps))
        ps=copy.deepcopy(self.ps); ps.append("junk"); cases.append((self.rows,ps))
        t=copy.deepcopy(self.rows); t[0]["dirty"]=t[1]["dirty"]; cases.append((t,copy.deepcopy(self.ps)))
        t=copy.deepcopy(self.rows); t[0]["gold"]="9" if t[1]["gold"]!="9" else "0"; cases.append((t,copy.deepcopy(self.ps)))
        for t,ps in cases:
            with self.assertRaises(ValueError): score.summarize(t,ps)
if __name__=="__main__": unittest.main()

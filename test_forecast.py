import unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from forecast import TARGET,SENSORS,features,partitions,load_data,run


def fixture(n=1200):
    rng=np.random.default_rng(42); idx=pd.date_range('2020-01-01',periods=n,freq='h'); x=np.arange(n)
    f=pd.DataFrame({c:20+i+np.sin(x/5)+rng.normal(0,.2,n) for i,c in enumerate(SENSORS)},index=idx)
    f[TARGET]=2+np.sin(x/5)+rng.normal(0,.1,n)
    return f

class Tests(unittest.TestCase):
    def test_no_future_inputs(self):
        f=fixture(60); X,y=features(f,6)
        self.assertEqual(y.iloc[10],f[TARGET].iloc[16]); self.assertEqual(X[SENSORS[0]+'_lag3'].iloc[10],f[SENSORS[0]].iloc[7]); self.assertNotIn(TARGET,X)
        f.iloc[11:]=999; other,_=features(f,6); pd.testing.assert_series_equal(X.iloc[10],other.iloc[10])
    def test_split_boundaries(self):
        idx=fixture().index; (tr,va,te),(a,b)=partitions(idx,24)
        self.assertTrue(((idx[tr]+pd.Timedelta(hours=24))<a).all()); self.assertTrue(((idx[va]+pd.Timedelta(hours=24))<b).all()); self.assertTrue((idx[te]>=b).all()); self.assertFalse((tr&va).any())
    def test_ingestion_missing_values_and_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'fixture.csv'; f=fixture(60); f=f.drop(f.index[5]); f.iloc[0,f.columns.get_loc(TARGET)]=-200
            f['Date']=f.index.strftime('%d/%m/%Y'); f['Time']=f.index.strftime('%H:%M:%S'); f.to_csv(p,index=False)
            loaded,info=load_data(p); self.assertEqual(info['inserted_missing_hours'],1); self.assertTrue(pd.isna(loaded[TARGET].iloc[0])); self.assertTrue(loaded.iloc[5].isna().all())
    def test_end_to_end_on_invented_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'fixture.csv'; f=fixture(); f['Date']=f.index.strftime('%d/%m/%Y'); f['Time']=f.index.strftime('%H:%M:%S'); f.to_csv(p,index=False)
            result=run(p,Path(tmp)/'results'); self.assertEqual(set(result['horizons']),{'0','1','6','24'}); self.assertTrue((Path(tmp)/'results/forecast_examples.png').is_file())
            for h in (0,1,6,24):
                pred=pd.read_csv(Path(tmp)/'results'/f'predictions_{h}h.csv'); self.assertTrue(((pd.to_datetime(pred.target_time)-pd.to_datetime(pred.issue_time))==pd.Timedelta(hours=h)).all()); self.assertTrue(np.isfinite(pred.predicted).all())
            from forecast_report import build_payload, render, figures
            root=Path(tmp)/'results'
            payload=build_payload(root,p)
            self.assertEqual(len(payload["horizons"]["24"]["rows"]),result["horizons"]["24"]["test"]["n"])
            self.assertTrue(all(0 < d["n"] <= 24 for d in payload["horizons"]["24"]["days"]))
            self.assertNotIn("__DATA__",render(payload))
            figures(payload,root)
            self.assertTrue((root/"horizon-comparison.png").is_file())
            self.assertTrue((root/"daily-persistence.png").is_file())
            broken=pd.read_csv(root/"predictions_6h.csv")
            broken.loc[0,"observed"]+=1
            broken.to_csv(root/"predictions_6h.csv",index=False)
            with self.assertRaises(ValueError): build_payload(root,p)
if __name__=='__main__':unittest.main()

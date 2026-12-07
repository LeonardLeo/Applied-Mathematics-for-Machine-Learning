import unittest
import numpy as np
from sklearn.linear_model import LinearRegression,Ridge
from statistical_learning import least_squares,gaussian_map,design,PooledGaussian
class Tests(unittest.TestCase):
    def test_linear_reference(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,5));y=rng.normal(size=100)
        np.testing.assert_allclose(design(x)@least_squares(x,y),LinearRegression().fit(x,y).predict(x),atol=1e-10)
    def test_map_reference(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,5));y=rng.normal(size=100)
        np.testing.assert_allclose(design(x)@gaussian_map(x,y,3),Ridge(alpha=3).fit(x,y).predict(x),atol=1e-10)
    def test_singular_covariance(self):
        x=np.array([[0,0],[1,1],[10,10],[11,11]],dtype=float);y=np.array([0,0,1,1])
        m=PooledGaussian(.1).fit(x,y);np.testing.assert_array_equal(m.predict(x),y)
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):gaussian_map([[1],[2]],[1,2],-1)
        with self.assertRaises(ValueError):least_squares([[float("nan")]],[0])
    def test_conditioning(self):
        from estimator_stability import conditioning
        rows=conditioning()
        self.assertGreater(rows[-1]["condition_design"],1e8)
        self.assertLess(rows[-1]["svd_error"],1e-5)
        self.assertTrue(all(r["svd_error"]>=0 for r in rows))
    def test_bias_variance_identity(self):
        from estimator_stability import bias_variance
        rows=bias_variance(20)
        for r in rows:
            self.assertAlmostEqual(r["slope_mse"],r["slope_bias_squared"]+r["slope_variance"])
            self.assertAlmostEqual(r["prediction_mse"],r["prediction_bias_squared"]+r["prediction_variance"])
        self.assertLess(rows[-1]["slope_variance"],rows[0]["slope_variance"])
    def test_intercept_unpenalised(self):
        x=np.arange(20).reshape(10,2)
        np.testing.assert_allclose(gaussian_map(x,np.full(10,7.),1000),[7,0,0],atol=1e-10)
    def test_covariance_reference(self):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        rng=np.random.default_rng(4);x=rng.normal(size=(60,4));y=np.repeat([0,1,2],20)
        m=PooledGaussian(0).fit(x,y)
        residual=np.vstack([x[y==c]-x[y==c].mean(axis=0) for c in np.unique(y)])
        cov=residual.T@residual/(len(y)-3)
        np.testing.assert_allclose(m.cov,cov,atol=1e-9)
        ref=np.column_stack([-.5*np.einsum("ij,ij->i",x-mean,(x-mean)@np.linalg.inv(m.cov))+p for mean,p in zip(m.means,m.log_prior)])
        np.testing.assert_allclose(m.scores(x),ref,atol=1e-10)
    def test_selection_grid(self):
        from estimator_stability import choose_parameters,ALPHAS,SHRINKAGES
        rng=np.random.default_rng(8);x=rng.normal(size=(60,3));y=rng.normal(size=60);labels=np.repeat([0,1],30)
        reg,cls,a,s=choose_parameters(x,y,labels)
        self.assertIn(a,ALPHAS);self.assertIn(s,SHRINKAGES)
        self.assertEqual(len(reg),len(ALPHAS));self.assertEqual(len(cls),len(SHRINKAGES))
        self.assertTrue(all(len(r["fold_mae"])==5 for r in reg))
        self.assertTrue(all(len(r["fold_f1"])==5 for r in cls))
        self.assertEqual(a,min(reg,key=lambda r:r["mean_mae"])["alpha"])
        self.assertEqual(s,max(cls,key=lambda r:r["mean_f1"])["shrinkage"])
    def test_unfitted_and_shape(self):
        with self.assertRaises(ValueError):PooledGaussian().predict([[1]])
        with self.assertRaises(ValueError):PooledGaussian().fit([[1],[2]],[[0],[1]])
        with self.assertRaises(ValueError):design(np.empty((3,0)))
    def test_covariance_tradeoff(self):
        from estimator_stability import covariance_experiment,SHRINKAGES
        rows=covariance_experiment()
        self.assertEqual([r["shrinkage"] for r in rows],list(SHRINKAGES))
        self.assertTrue(all(r["min_eigenvalue"]>0 for r in rows))
        self.assertGreater(rows[0]["condition"],1e5)
        self.assertAlmostEqual(rows[-1]["condition"],1)
        self.assertGreater(rows[0]["test_macro_f1"],rows[-1]["test_macro_f1"])
if __name__=="__main__":unittest.main()

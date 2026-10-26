from scripts.make_figures import scaling_points


def test_scaling_chooses_one_point_per_n_across_graph_degrees():
    def row(n,m,tune_r,tune_qps,test_qps):
        return dict(experiment='part3',index='HNSW',build_params=f'N={n},M={m}',
                    tune_recall=tune_r,tune_qps=tune_qps,recall=.96,qps=test_qps)
    rows=[row(100000,8,.94,500,900),row(100000,12,.96,400,450),
          row(100000,16,.98,350,600),row(300000,16,.97,200,210)]
    assert scaling_points(rows,'HNSW')==[(100000,450),(300000,210)]

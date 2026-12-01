        if not pa:
            raise RuntimeError("HET_NODE1_PLUSARGS not set (Iris node plusargs incl. +loadmem-bin)")
        self.roots = [FireSimServerNode("f2_hetero_boom_d2d"), FireSimServerNode("f2_iris_study_16mb_m7n8p3_fix_q8", plusarg_passthrough=pa)]

    def hetero_megaboom_iris_b3_config(self) -> None:
        import os
        pa = os.environ.get("HET_NODE1_PLUSARGS")
        if not pa:
            raise RuntimeError("HET_NODE1_PLUSARGS not set (Iris node plusargs incl. +loadmem-bin)")
        self.roots = [FireSimServerNode("f2_hetero_megaboom_d2d"), FireSimServerNode("f2_iris_study_16mb_m7n8p3_fix_q8", plusarg_passthrough=pa)]

    def hetero_megaboom_iris_config(self) -> None:
        self.roots = [FireSimServerNode("f2_hetero_megaboom_d2d"), FireSimServerNode("f2_iris_study_16mb_m7n8p3_fix_q8")]


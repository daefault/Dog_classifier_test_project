import os

os.environ["OMP_NUM_THREADS"] = "4"   # должно быть до первого импорта tensorflow/torch
import tensorflow as tf

# 4 = число физических ядер CPU (поменяйте под свою машину)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(4)

from fastapi import FastAPI

from app.routers import router

app = FastAPI(title="Dog Breed Classifier API", version="1.0.0")
app.include_router(router)

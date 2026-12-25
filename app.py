import streamlit as st
import pandas as pd
from samplers import experiment
st.set_page_config(page_title='Bayesian computation lab',layout='wide');st.title('Multimodal MCMC laboratory')
d=st.slider('Component separation',2.,12.,8.,.5);n=st.slider('Iterations per chain',2000,20000,8000,1000)
if st.button('Run samplers',type='primary'):
    a,b,s=experiment(n,n//5,d);st.line_chart(pd.DataFrame({'Random walk':a,'Parallel tempering (cold chain)':b}));st.dataframe(s)
    st.caption('Four temperatures use four times as many proposals. A mixing illustration, not equal-cost efficiency benchmarking.')

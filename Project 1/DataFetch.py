import yfinance as yf
import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd
import scipy.optimize as optimization 


 
def  download_data(stocks, start_date, end_date):
    """ defines a ticker and gets historical data for each stock in stocks list. this is useful when
      trying to calculate mean and variance of data. 
      parameters: none 
      
      returns - a pandas dataframe of the stock closing values for each stock
     over the time period chosen"""
    # name of the stock (key) - stock values
    stock_data = {}
    for stock in stocks:
        # the Ticker in yf is he main input variable 
        ticker = yf.Ticker(stock)
        stock_data[stock] = ticker.history(start = start_date, end = end_date)['Close']

    return pd.DataFrame(stock_data)
    






import numpy as np
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as optimization

from calculations import calc_return, generate_portfolios, optimize_portfolio, print_optimal_portfolio
from DataFetch import download_data
from plot_data import show_optimal_portfolio

# stock we want to track
stocks = ['FDP','SOYB','BEAM']                 
# historical data dates 
startDate = '2015-08-01'
endDate = '2023-01-01'

if __name__ ==  "__main__":
    print(download_data(stocks, startDate, endDate))
    dataset = download_data(stocks, startDate, endDate)
    log_daily_returns = calc_return(dataset)
    #show_statistics(log_daily_returns)
    # all 3 are lists 
    means, risks, pweights = generate_portfolios(log_daily_returns,stocks)
    
    optimum = optimize_portfolio(pweights, log_daily_returns, stocks)
    # prints optimal portfolio weights, expected return and sharpe ratio
    print_optimal_portfolio(optimum, log_daily_returns)
    show_optimal_portfolio(optimum, log_daily_returns, means, risks)
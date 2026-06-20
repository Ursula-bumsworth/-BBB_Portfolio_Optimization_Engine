# file for anything involving calcualtions 
import numpy as np
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as optimization


# on avergae there are 252 trading days in a year 
NUM_TRADING_DAYS = 252
# we will generate random w weights (different portfolios)
NUM_PORTFOLIOS = 10000

def calc_return(data):
    """ Caclualtes the log returns of each stock in the dataframe given. 
    parameter: data - a dataframe of stock daily stock closing prices (dataframe)
    
    returns - the log returns for each day (dataframe)"""

    log_return = np.log(data/data.shift(1))
    # first return will be NaN, so return rows after that 
    return log_return[1:]

def generate_portfolios(returns,stock):
    """ Generates random portfolios by creating random weights for each
      stock and calculating the mean and volatility of the portfolio using the formula discussed in lectures
      
      parameters:
      returns - a dataframe with the log returns of each stock
      
      returns: a tuple of three numpy arrays - weights, means and risks of the generated portfolios"""
    # list for the means of each portfolio 
    portfolio_means = [] 
    # list of the standard deviation of each stock 
    portfolio_risks = [] 
    # list of the weigths for each portfolio 
    portfolio_weights = [] 
    for i in range(NUM_PORTFOLIOS):
        # generate a list random numbers 
        w = np.random.random(len(stock))
        #normalise weights
        w /= np.sum(w)
        portfolio_weights.append(w)
        portfolio_means.append(np.sum(returns.mean()*w)*NUM_TRADING_DAYS)
        # matrix multiplication of Transpose matrix of weigths, covariance matrix and w 
        portfolio_risks.append(np.sqrt(np.dot(w.T, np.dot(returns.cov()*NUM_TRADING_DAYS, w))))
    return np.array(portfolio_means), np.array(portfolio_risks), np.array(portfolio_weights)

def statistics(weights, returns):
    """ calculates the expected return and volatility of the portfolio and the sharpe ratio
    
    parameters: 
    weights - a list of weights for each stock (matrix)
    returns - a dataframe with the log returns of each stock
    
    returns: a numpy array with the expected return, volatility and sharpe ratio of the portfolio"""
    portfolio_return = np.sum(returns.mean() * weights) * NUM_TRADING_DAYS
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * NUM_TRADING_DAYS, weights)))
    
    # here we set the risk free rate to 0
    return np.array([portfolio_return, portfolio_volatility, portfolio_return/portfolio_volatility]) 


#scipy optimize module can find the minimum of a function
#the max of f(x) is the min of -f(x)
def min_function_sharpe(weights, returns):
    return -statistics(weights, returns)[2] 

def optimize_portfolio(weights, returns, stock):
    """ finds the most optimal portfolio by maximising the Sharpe ratio using the scipy optimize module
    parameters:
    weights - a list of weights for each stock (matrix)
    returns - a dataframe with the log returns of each stock
    
    returns- the optimal weights for each stock in the portfolio that maximises the Sharpe ratio"""
    # lambda x makes sure we use 100% of our money 
    constraints = {'type': 'eq', 'fun': lambda x : np.sum(x) -1 }
    # weights can be 1 at most: 1 when 100% of money is invested into a stock
    bounds = tuple((0,1) for _ in range(len(stock)))
    # x0 is the initial value (guess), args is the argument to pass into the function, method is the optimization method to use, bounds is the bounds for the weights and constraints is the constraint for the optimization
    return optimization.minimize(fun=min_function_sharpe, x0=weights[0], args= returns, 
                          method = 'SLSQP', bounds = bounds, constraints = constraints)


def print_optimal_portfolio(optimum, returns):
    # x is the solution array that contains the optimal weights for each stock
    print("Optimal portfolio weights",  optimum['x'].round(3))
    print("Expected return, volatility and Sharpe ratio:" 
          , statistics(optimum['x'].round(3), returns))


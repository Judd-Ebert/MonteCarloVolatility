import numpy as np
import matplotlib.pyplot as plt



class MonteCarloOption:
    def __init__(self, S0, K, T, r, n_simulations = 10000, isCall = True, n_steps = 252, random_seed = None):
        self.isCall = isCall #True = call, false = put
        self.n_steps = n_steps #Number of days in stock market trading year
        self.S0 = S0 #Initial stock price
        self.K = K #Strike price(price at which the buyer has the right to buy/sell)
        self.T = T # Years to maturity
        self.r = r #Risk-free rate(the rate at which a 0-risk investment will return, often based on U.S. Treasury bills)
        self.n_simulations = n_simulations #number of simulations
        self.random_seed = random_seed

        if random_seed is not None:
            np.random.seed(random_seed)
            
    def simulate(self, sigma):
        """
        Simulate n_simulations of stock paths under GBM for a given volatility Sigma.
        Returns: discounted payoffs at maturity.
        
        """
        dt = self.T / self.n_steps
        
        # vectorized standard normal shocks
        Z = np.random.normal(size=(self.n_simulations, self.n_steps-1))
        
        #log returns
        log_returns = (self.r - .05*sigma**2)*dt + sigma*np.sqrt(dt) * Z

        
        S_paths = np.zeros((self.n_simulations, self.n_steps))
        S_paths[:, 0] = self.S0 # Set first column to S0 in all rows
        S_paths[:,1:] = self.S0 * np.exp(np.cumsum(log_returns, axis=1))
        
        
        #final prices & payoff
        ST = S_paths[:, -1] #Final stock prices
        if self.isCall: 
            payoffs = np.maximum(ST - self.K, 0)
        else:
            payoffs = np.maximum(self.K - ST, 0)

        discounted_payoffs = np.exp(-self.r * self.T) * (payoffs) #Discounted payoff to today's money
        
        return discounted_payoffs
    
    def price(self, sigmas):
        discounted_payoffs = self.simulate(sigmas)
        mean_price = np.mean(discounted_payoffs)
        std_dev = np.std(discounted_payoffs)
        se = std_dev / np.sqrt(self.n_simulations)
        ci_lower = mean_price - 1.96 * se # 1.96 to keep within 95% range
        ci_upper = mean_price + 1.96 * se # 1.96 to keep within 95% range
        
        return mean_price, se, ci_lower, ci_upper
    
    def volatility_sweep(self, sigmas, plot):
        call_prices = []
        ses = []
        ci_lowers = []
        ci_uppers = []
        
        for sigma in sigmas:
            mean, se, ci_lower, ci_upper = self.price(sigma)
            call_prices.append(mean)
            ses.append(se)
            ci_lowers.append(ci_lower)
            ci_uppers.append(ci_upper)
            
        if(plot):
            #plot
            plt.plot(sigmas, call_prices, marker="o", label="Monte Carlo Estimate")
            plt.fill_between(sigmas, ci_lowers, ci_uppers, color="gray", alpha=0.2, label="95% CI")
            plt.xlabel("Volatility")
            plt.ylabel("Avg. Call Price")
            plt.title("Call Price vs. Volatility")
            plt.legend()
            plt.grid(True)
            plt.show()
        
        return call_prices, ses, ci_lowers, ci_uppers
    
    
if __name__ == "__main__":
    sigmas = np.linspace(0.1, 0.9, 9)
    mc_option = MonteCarloOption(S0=100, K=105, T=1, r=0.05, n_simulations=10000, random_seed=42)
    mc_option.volatility_sweep(sigmas, True)

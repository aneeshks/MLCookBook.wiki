##### Most of the sources are copied from internet (Thanks to those amazing guys). Please see references.

Pros: Easy to interpret results, computationally inexpensive 

Cons: Poorly models nonlinear data
Works with: Numeric values, nominal values


### Introduction

Linear Regression is a supervised machine learning algorithm where the predicted output is continuous and has a constant slope. It’s used to predict values within a continuous range, (e.g. sales, price) rather than trying to classify them into categories (e.g. cat, dog). There are two main types:


### Simple regression

Simple linear regression uses traditional slope-intercept form, where m and b are the variables our algorithm will try to “learn” to produce the most accurate predictions. x represents our input data and y represents our prediction.

y=mx+b

### Multivariable regression

A more complex, multi-variable linear equation might look like this, where w represents the coefficients, or weights, our model will try to learn.

f(x,y,z)=w1x+w2y+w3z

The variables x,y,z represent the attributes, or distinct pieces of information, we have about each observation. For sales predictions, these attributes might include a company’s advertising spend on radio, TV, and newspapers.

Sales = w1Radio + w2TV + w3News


### Making predictions

Our prediction function outputs an estimate of sales given a company’s radio advertising spend and our current values for Weight and Bias.

Sales=Weight⋅Radio + Bias

Weight
the coefficient for the Radio independent variable. In machine learning we call coefficients weights.
Radio
the independent variable. In machine learning we call these variables features.
Bias
the intercept where our line intercepts the y-axis. In machine learning we can call intercepts bias. Bias offsets all predictions that we make.

Our algorithm will try to learn the correct values for Weight and Bias. By the end of our training, our equation will approximate the line of best fit.

https://ml-cheatsheet.readthedocs.io/en/latest/_images/linear_regression_line_intro.png


### Cost function

Given our simple linear equation y=mx+b, we can calculate MSE as:


<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mi>M</mi>
  <mi>S</mi>
  <mi>E</mi>
  <mo>=</mo>
  <mfrac>
    <mn>1</mn>
    <mi>N</mi>
  </mfrac>
  <munderover>
    <mo>&#x2211;<!-- ∑ --></mo>
    <mrow class="MJX-TeXAtom-ORD">
      <mi>i</mi>
      <mo>=</mo>
      <mn>1</mn>
    </mrow>
    <mrow class="MJX-TeXAtom-ORD">
      <mi>n</mi>
    </mrow>
  </munderover>
  <mo stretchy="false">(</mo>
  <msub>
    <mi>y</mi>
    <mi>i</mi>
  </msub>
  <mo>&#x2212;<!-- − --></mo>
  <mo stretchy="false">(</mo>
  <mi>m</mi>
  <msub>
    <mi>x</mi>
    <mi>i</mi>
  </msub>
  <mo>+</mo>
  <mi>b</mi>
  <mo stretchy="false">)</mo>
  <msup>
    <mo stretchy="false">)</mo>
    <mn>2</mn>
  </msup>
</math>



N is the total number of observations (data points)
1/N∑ni=1 is the mean
yi is the actual value of an observation and mxi+b is our prediction


Mean Absolute Error, or L1 loss.

def L1(yHat, y):

     return np.sum(np.absolute(yHat - y))

Mean Squared Error, or L2 loss.

def MSE(yHat, y):

     return np.sum((yHat - y)**2) / y.size

def cost_function(radio, sales, weight, bias):

    companies = len(radio)

    total_error = 0.0

    for i in range(companies):

        total_error += (sales[i] - (weight*radio[i] + bias))**2

    return total_error / companies


### Gradient descent

To minimize MSE we use Gradient Descent to calculate the gradient of our cost function. [TODO: Slightly longer explanation].

Math

There are two parameters (coefficients) in our cost function we can control: weight m and bias b. Since we need to consider the impact each one has on the final prediction, we use partial derivatives. To find the partial derivatives, we use the Chain rule. 
We need the chain rule because (y−(mx+b))2 is really 2 nested functions: the inner function y−mx+b and the outer function x2.

Returning to our cost function:


<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mi>f</mi>
  <mo stretchy="false">(</mo>
  <mi>m</mi>
  <mo>,</mo>
  <mi>b</mi>
  <mo stretchy="false">)</mo>
  <mo>=</mo>
  <mfrac>
    <mn>1</mn>
    <mi>N</mi>
  </mfrac>
  <munderover>
    <mo>&#x2211;<!-- ∑ --></mo>
    <mrow class="MJX-TeXAtom-ORD">
      <mi>i</mi>
      <mo>=</mo>
      <mn>1</mn>
    </mrow>
    <mrow class="MJX-TeXAtom-ORD">
      <mi>n</mi>
    </mrow>
  </munderover>
  <mo stretchy="false">(</mo>
  <msub>
    <mi>y</mi>
    <mi>i</mi>
  </msub>
  <mo>&#x2212;<!-- − --></mo>
  <mo stretchy="false">(</mo>
  <mi>m</mi>
  <msub>
    <mi>x</mi>
    <mi>i</mi>
  </msub>
  <mo>+</mo>
  <mi>b</mi>
  <mo stretchy="false">)</mo>
  <msup>
    <mo stretchy="false">)</mo>
    <mn>2</mn>
  </msup>
</math>


We can calculate the gradient of this cost function as:


<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mtable columnalign="right left" rowspacing="3pt" columnspacing="0em" displaystyle="true">
    <mtr>
      <mtd>
        <msup>
          <mi>f</mi>
          <mo>&#x2032;</mo>
        </msup>
        <mo stretchy="false">(</mo>
        <mi>m</mi>
        <mo>,</mo>
        <mi>b</mi>
        <mo stretchy="false">)</mo>
        <mo>=</mo>
        <mrow>
          <mo>[</mo>
          <mtable rowspacing="4pt" columnspacing="1em">
            <mtr>
              <mtd>
                <mfrac>
                  <mrow>
                    <mi>d</mi>
                    <mi>f</mi>
                  </mrow>
                  <mrow>
                    <mi>d</mi>
                    <mi>m</mi>
                  </mrow>
                </mfrac>
              </mtd>
            </mtr>
            <mtr>
              <mtd>
                <mfrac>
                  <mrow>
                    <mi>d</mi>
                    <mi>f</mi>
                  </mrow>
                  <mrow>
                    <mi>d</mi>
                    <mi>b</mi>
                  </mrow>
                </mfrac>
              </mtd>
            </mtr>
          </mtable>
          <mo>]</mo>
        </mrow>
        <mo>=</mo>
        <mrow>
          <mo>[</mo>
          <mtable rowspacing="4pt" columnspacing="1em">
            <mtr>
              <mtd>
                <mfrac>
                  <mn>1</mn>
                  <mi>N</mi>
                </mfrac>
                <mo>&#x2211;<!-- ∑ --></mo>
                <mo>&#x2212;<!-- − --></mo>
                <mn>2</mn>
                <msub>
                  <mi>x</mi>
                  <mi>i</mi>
                </msub>
                <mo stretchy="false">(</mo>
                <msub>
                  <mi>y</mi>
                  <mi>i</mi>
                </msub>
                <mo>&#x2212;<!-- − --></mo>
                <mo stretchy="false">(</mo>
                <mi>m</mi>
                <msub>
                  <mi>x</mi>
                  <mi>i</mi>
                </msub>
                <mo>+</mo>
                <mi>b</mi>
                <mo stretchy="false">)</mo>
                <mo stretchy="false">)</mo>
              </mtd>
            </mtr>
            <mtr>
              <mtd>
                <mfrac>
                  <mn>1</mn>
                  <mi>N</mi>
                </mfrac>
                <mo>&#x2211;<!-- ∑ --></mo>
                <mo>&#x2212;<!-- − --></mo>
                <mn>2</mn>
                <mo stretchy="false">(</mo>
                <msub>
                  <mi>y</mi>
                  <mi>i</mi>
                </msub>
                <mo>&#x2212;<!-- − --></mo>
                <mo stretchy="false">(</mo>
                <mi>m</mi>
                <msub>
                  <mi>x</mi>
                  <mi>i</mi>
                </msub>
                <mo>+</mo>
                <mi>b</mi>
                <mo stretchy="false">)</mo>
                <mo stretchy="false">)</mo>
              </mtd>
            </mtr>
          </mtable>
          <mo>]</mo>
        </mrow>
      </mtd>
    </mtr>
  </mtable>
</math>

Code 
To solve for the gradient, we iterate through our data points using our new weight and bias values and take the average of the partial derivatives. The resulting gradient tells us the slope of our cost function at our current position (i.e. weight and bias) and the direction we should update to reduce our cost function (we move in the direction opposite the gradient). The size of our update is controlled by the learning rate.


def update_weights(radio, sales, weight, bias, learning_rate):

    weight_deriv = 0
    bias_deriv = 0
    companies = len(radio)

    for i in range(companies):
        # Calculate partial derivatives
        # -2x(y - (mx + b))
        weight_deriv += -2*radio[i] * (sales[i] - (weight*radio[i] + bias))

        # -2(y - (mx + b))
        bias_deriv += -2*(sales[i] - (weight*radio[i] + bias))

    # We subtract because the derivatives point in direction of steepest ascent
    weight -= (weight_deriv / companies) * learning_rate
    bias -= (bias_deriv / companies) * learning_rate

    return weight, bias



### Training

Training a model is the process of iteratively improving your prediction equation by looping through the dataset multiple times, each time updating the weight and bias values in the direction indicated by the slope of the cost function (gradient). Training is complete when we reach an acceptable error threshold, or when subsequent training iterations fail to reduce our cost.

Before training we need to initializing our weights (set default values), set our hyperparameters (learning rate and number of iterations), and prepare to log our progress over each iteration.


Code
def train(radio, sales, weight, bias, learning_rate, iters):

    cost_history = []

    for i in range(iters):
        weight,bias = update_weights(radio, sales, weight, bias, learning_rate)

        #Calculate cost for auditing purposes
        cost = cost_function(features, targets, weights)
        cost_history.append(cost)

        # Log Progress
        if i % 10 == 0:
            print "iter: "+str(i) + " cost: "+str(cost)

    return weight, bias, cost_history



### Model evaluation
If our model is working, we should see our cost decrease after every iteration.

Logging
iter=1     weight=.03    bias=.0014    cost=197.25
iter=10    weight=.28    bias=.0116    cost=74.65
iter=20    weight=.39    bias=.0177    cost=49.48
iter=30    weight=.44    bias=.0219    cost=44.31
iter=30    weight=.46    bias=.0249    cost=43.28

Visualizing

https://ml-cheatsheet.readthedocs.io/en/latest/_images/linear_regression_line_4.png

Cost history

https://ml-cheatsheet.readthedocs.io/en/latest/_images/linear_regression_training_cost.png

Summary
By learning the best values for weight (.46) and bias (.25), we now have an equation that predicts future sales based on radio advertising investment.

Sales=.46Radio+.025



Peter's description: Look for different annotations in Machine learning in action book.

The way it works
1) Take partial derivatives of MSE with respect to w(weight)
2) Equate this formaule to zero and solve to get the parameters using linear algebra. 


### Multivariable regression
### Growing complexity
### Normalization
### Making predictions
### Initialize weights
### Simplifying with matrices
### Bias term
### Model evaluation
### Reference: 
##### https://ml-cheatsheet.readthedocs.io/en/latest/linear_regression.html





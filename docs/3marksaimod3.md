# **1.Explain the properties of min-max algorithm.** 

The **Min-Max algorithm** is used in game-playing AI to determine the best move by considering the possible moves of both players. 

Its main properties are: 

1. **Two-player:** It is designed for games involving two players, such as chess or tic-tac-toe. 

2. **Zero-sum:** One player's gain is the other player's loss. The algorithm assumes that both players play optimally. 

3. **Decision-making:** It builds a game tree and selects the move that **maximizes the minimum possible gain** for the current player. 

4. **Alternating turns:** The algorithm considers the moves of both **MAX** (trying to maximize the score) and **MIN** (trying to minimize the score). 

**In short:** Min-Max chooses the best possible move by assuming that the opponent will always make the best move against it. 

# **2.Define the term least constraining value in CSP** 

The **least constraining value** is a heuristic used in a **Constraint Satisfaction Problem (CSP)** to select a value for a variable. 

It chooses the value that **rules out the fewest possible values for the neighboring variables** . Thus, it leaves maximum flexibility for assigning values to the remaining variables. 

**Example:** If variable **B** can take `{1, 2, 3}` and choosing `B = 1` removes 2 choices from neighboring variable **C** , while `B = 2` removes only 1 choice, then **B = 2** is the least constraining value. 

**Purpose:** LCV helps reduce unnecessary backtracking and improves the efficiency of the CSP search. 

# **3.Define node consistency with an example.** 

## **Node Consistency** 

**Definition:** A single variable is said to be **node consistent** if all the values in its domain satisfy the unary constraints imposed on that variable. 

## **Example:** 

Consider a variable X with domain: 



<!-- Start of picture text -->
D(X) = {1, 2, 3, 4, 5}<br>Suppose the unary constraint is X> 2.<br>After applying the constraint, the domain becomes:<br>D(X) = {3, 4, 5}<br>Now, all values satisfy the constraint. Therefore, variable X is node consistent.<br><!-- End of picture text -->

# **4.Define Constraint Satisfaction Problem with an example.** 

**Definition:** A Constraint Satisfaction Problem (CSP) is a problem-solving technique in Artificial Intelligence where a problem is solved by assigning values to variables such that all the given constraints or rules are satisfied. 

A CSP consists of three main components: 

1. X (Variables): A set of variables to be assigned values. 2. D (Domains): A set of possible values for each variable. 

3. C (Constraints): Rules that restrict the values variables can take. 

**Example – Map Colouring Problem:** 

Consider three neighbouring regions A, B and C. They must be coloured using Red, Green and Blue such that no two neighbouring regions have the same colour. 



<!-- Start of picture text -->
Variables: X = {A, B, C}<br>Domains: D = {Red, Green, Blue}<br>Constraints: A ≠ B, B ≠ C, A ≠ C<br>One possible solution is:<br>• A = Red<br>B = Green<br>C = Blue<br><!-- End of picture text -->

Thus, all constraints are satisfied, and it is a valid CSP solution. 


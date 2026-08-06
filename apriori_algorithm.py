import numpy as np
import itertools
import scipy.sparse as sp
from functools import reduce

def prune(k_minus_one_above_threshold: dict,k: int) -> list:
    """Generates and prunes candidate k-itemsets."""
    # convert itemset to tuple for memory purposes and to signal immutability
    sorted_itemsets = sorted([sorted(itemset) for itemset in k_minus_one_above_threshold.keys()])
    candidates = []

    for i in range(len(sorted_itemsets)):
        for j in range(i+1, len(sorted_itemsets)):
            if sorted_itemsets[i][:k-2] == sorted_itemsets[j][:k-2]:
                candidate = frozenset(sorted_itemsets[i]).union(frozenset(sorted_itemsets[j]))
                possible_subsets = [frozenset(s) for s in itertools.combinations(candidate,k-1)]
                if all(subset in k_minus_one_above_threshold for subset in possible_subsets):
                    candidates.append(candidate)

    return candidates

def _apriori_sparse(basket_data_matrix: sp.spmatrix, min_support_threshold: int) -> dict:
    """apriori() for matrices too large to hold densely.
    Support becomes an intersection size. CSC (compressed sparse column) already stores, per
    column, the sorted row indices where that column is nonzero 
    (the TID lists); so support(itemset) is just the size of the
    intersection of its items' TID lists.
    """
    # Ensure matrix is strictly boolean and canonical (sorted, no duplicate/explicit-zero
    # entries) so indptr differences and index arrays are exact, sorted TID-lists.
    basket_data_matrix = basket_data_matrix.tocsc().astype(bool)
    basket_data_matrix.sum_duplicates()
    basket_data_matrix.eliminate_zeros()
    basket_data_matrix.sort_indices()
    indptr, indices = basket_data_matrix.indptr, basket_data_matrix.indices

    def rows(item):
        """TID(transaction ID) list. Find all rows with a 1 in column item."""
        return indices[indptr[item]:indptr[item + 1]]

    # Find valid one-itemsets here since don't need to prune
    above_threshold = {
        frozenset([i]): indptr[i + 1] - indptr[i]
        for i in range(basket_data_matrix.shape[1])
        if indptr[i + 1] - indptr[i] >= min_support_threshold
    }
    valid_one_itemsets = [list(k)[0] for k in above_threshold.keys()]

    # Also find valid two-itemsets here since all combos of valid one-itemsets are candidates (i.e., again, don't
    # need to prune)
    two_above_threshold = {}
    for item1, item2 in itertools.combinations(valid_one_itemsets, 2):
        support = np.intersect1d(rows(item1), rows(item2), assume_unique=True).size
        if support >= min_support_threshold:
            two_above_threshold[frozenset([item1, item2])] = support

    above_threshold.update(two_above_threshold)

    k = 3
    k_minus_one_above_threshold = two_above_threshold
    while k_minus_one_above_threshold: # Apriori algorithm
        candidates = prune(k_minus_one_above_threshold, k)

        k_minus_one_above_threshold = {}
        for candidate in candidates:
            support = reduce(
                lambda rows_a, rows_b: np.intersect1d(rows_a, rows_b, assume_unique=True),
                (rows(item) for item in candidate),
            ).size
            if support >= min_support_threshold:
                k_minus_one_above_threshold[candidate] = support

        above_threshold.update(k_minus_one_above_threshold)
        k += 1

    return above_threshold

def apriori(basket_data_matrix, min_support_threshold: int) -> dict:
    """Finds itemsets with support greater than threshold using the Apriori algorithm.
    Accepts dense (m, n) ndarray or a scipy.sparse matrix"""
    if sp.issparse(basket_data_matrix):
        return _apriori_sparse(basket_data_matrix, min_support_threshold)

    m,n = basket_data_matrix.shape
    # Ensure matrix is strictly boolean to optimize later bitwise operations
    basket_data_matrix = basket_data_matrix.astype(bool)

    # Find valid one-itemsets here since don't need to prune
    one_supports = np.sum(basket_data_matrix, axis=0)
    above_threshold = {
        frozenset([i]): support 
        for i, support in enumerate(one_supports) 
        if support >= min_support_threshold
    }
    valid_one_itemsets = [list(k)[0] for k in above_threshold.keys()]

    # Also find valid two-itemsets here since all combos of valid one-itemsets are candidates (i.e., again, don't
    # need to prune)
    two_above_threshold = {}
    for item1,item2 in itertools.combinations(valid_one_itemsets,2):
        # Convert bool back to int for dot product
        support = np.dot(basket_data_matrix[:, item1].astype(int), basket_data_matrix[:, item2].astype(int))
        if support >= min_support_threshold:
            two_above_threshold[frozenset([item1, item2])] = support

    above_threshold.update(two_above_threshold)

    k=3
    k_minus_one_above_threshold = two_above_threshold
    while k_minus_one_above_threshold: # Apriori algorithm
        candidates = prune(k_minus_one_above_threshold, k)

        k_minus_one_above_threshold = {}
        for candidate in candidates:
            columns = list(candidate)
            support = basket_data_matrix[:, columns].all(axis=1).sum()
            if support >= min_support_threshold:
                k_minus_one_above_threshold[candidate] = support

        above_threshold.update(k_minus_one_above_threshold)
        k+=1

    return above_threshold

def is_strong(above_threshold: dict, m: int, min_conf_thresh: float) -> list:
    """Finds strong rules."""
    rules = []
    for itemset, support in above_threshold.items():
        if len(itemset) < 2:
            continue

        one_above_conf_thresh = {}
        for consequent in itemset:
            conf = support / above_threshold[itemset - frozenset([consequent])]
            if conf >= min_conf_thresh:
                one_above_conf_thresh[frozenset([consequent])] = conf

        above_conf_thresh = one_above_conf_thresh
        
        two_above_conf_thresh = {}
        if len(itemset) > 2: # antecedent must stay non-empty
            for cons1,cons2 in itertools.combinations(one_above_conf_thresh.keys(),2):
                consequent = cons1.union(cons2)
                conf = support / above_threshold[itemset - consequent]
                if conf >= min_conf_thresh:
                    two_above_conf_thresh[consequent] = conf
        
        above_conf_thresh.update(two_above_conf_thresh)
        
        k=3
        k_minus_one_above_conf_thresh = two_above_conf_thresh
        while k_minus_one_above_conf_thresh and k < len(itemset): # antecedent must stay non-empty
            candidates = prune(k_minus_one_above_conf_thresh, k)
        
            k_minus_one_above_conf_thresh = {}
            for candidate in candidates:
                conf = support / above_threshold[itemset - candidate]
                if conf >= min_conf_thresh:
                    k_minus_one_above_conf_thresh[candidate] = conf
        
            above_conf_thresh.update(k_minus_one_above_conf_thresh)
            k+=1

        rules.extend(
            (itemset - consequent, consequent, support, conf, conf / (above_threshold[consequent] / m))
            for consequent, conf in above_conf_thresh.items()
        )

    return rules

if __name__ == "__main__":
    np.random.seed(43)
    mat = np.random.randint(0,2,size=(100,10))
    
    above_threshold = apriori(mat, 20)
    
    print("FREQUENT ITEMSETS (by column index):")
    for itemset, support in above_threshold.items():
        print(f"Items {sorted(itemset)}: Support = {support}")

    rules = is_strong(above_threshold, mat.shape[0], 0.6)

    print("\nSTRONG RULES (by column index):")
    for antecedent, consequent, support, conf, lift in rules:
        print(f"{sorted(antecedent)} -> {sorted(consequent)}: Support = {support}, Confidence = {conf:.2f}, Lift = {lift:.2f}")
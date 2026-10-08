AliasColPair = tuple[str, str]  # (alias, column)
Stats = dict[tuple[str, str, str], list[float]]  # [(alias, join_column, conditioned_groupby_column)] -> [lp_norm]
DomainSizeStats = dict[tuple[str, str], int]  # [alias, conditioned_groupby_column] -> domain_size
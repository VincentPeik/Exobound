-- TPC-DS Query 34
with subquery as ( select ss_ticket_number -- # Turned a subquery into CTE
           , ss_customer_sk
      --     , count(*) cnt
      from store_sales,
           date_dim,
           store,
           household_demographics
      where ss_sold_date_sk = d_date_sk --# removed all table alias qualifiers. e.g. store_sales.ss_sold_date_sk -> ss_sold_date_sk
        and ss_store_sk = s_store_sk
        and ss_hdemo_sk = hd_demo_sk
        --and (date_dim.d_dom between 1 and 3 or date_dim.d_dom between 25 and 28)
        and (hd_buy_potential = '>10000' or
             hd_buy_potential = '0-500')
        -- and hd_vehicle_count > 0 --# TODO add back in, currently not supported to extract inequality predicates
        --and (case
        --         when household_demographics.hd_vehicle_count > 0
        --             then household_demographics.hd_dep_count / household_demographics.hd_vehicle_count
        --         else null
        --  end) > 1.2
        -- and date_dim.d_year in (2000, 2000 + 1, 2000 + 2)
        and (d_year = 2000 or d_year =  2000 + 1 or d_year =  2000 + 2) --# Turned "IN" predicate into "OR" predicates
        --and store.s_county in ('Ziebach County', 'Williamson County', 'Walker County', 'Ziebach County',
        --                       'Ziebach County', 'Ziebach County', 'Ziebach County', 'Ziebach County')
        and (s_county = 'Ziebach County' or s_county = 'Williamson County' or s_county = 'Walker County') --# converted "IN" again. Also removed duplicate 'Ziebach' County
      group by ss_ticket_number, ss_customer_sk )
select c_last_name
     , c_first_name
     , c_salutation
     , c_preferred_cust_flag
     , ss_ticket_number
     --, cnt
from subquery dn,
     customer
where ss_customer_sk = c_customer_sk
--  and cnt between 15 and 20
--order by c_last_name, c_first_name, c_salutation, c_preferred_cust_flag desc, ss_ticket_number;

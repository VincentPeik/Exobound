-- TPC-DS Query 46
with subquery as (select ss_ticket_number -- # turned subquery into CTE
           , ss_customer_sk
           , ca_city            bought_city
           --, sum(ss_coupon_amt) amt
           --, sum(ss_net_profit) profit
      from store_sales,
           date_dim,
           store,
           household_demographics,
           customer_address
      where ss_sold_date_sk = d_date_sk
        and ss_store_sk = s_store_sk
        and ss_hdemo_sk = hd_demo_sk
        and ss_addr_sk = ca_address_sk
        and (hd_dep_count = 8 or hd_vehicle_count = 4)
        --and date_dim.d_dow in (6, 0)
        and (d_dow = 6 or d_dow = 0)
        --and date_dim.d_year in (1999, 1999 + 1, 1999 + 2)
        and (d_year = 1999 or d_year = 1999 + 1 or d_year = 1999 + 2)
        -- and store.s_city in ('Five Points', 'Riverside', 'Fairview', 'Midway', 'Pleasant Hill')
        and (s_city = 'Five Points' or s_city = 'Riverside' or s_city = 'Fairview'
                 or s_city = 'Midway' or s_city = 'Pleasant Hill')
      group by ss_ticket_number, ss_customer_sk, ss_addr_sk, ca_city)
select c_last_name
     , c_first_name
     , ca_city
     , bought_city
     , ss_ticket_number
     --, amt
     --, profit
from subquery dn,
     customer,
     customer_address current_addr
where ss_customer_sk = c_customer_sk
  and c_current_addr_sk = ca_address_sk
--  and current_addr.ca_city <> bought_city
--order by c_last_name
--       , c_first_name
--       , ca_city
--       , bought_city
--       , ss_ticket_number
--limit 100;

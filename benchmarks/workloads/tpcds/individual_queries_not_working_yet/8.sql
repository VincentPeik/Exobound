-- TPC-DS Query 8
select s_store_name
     -- , sum(ss_net_profit)
from store_sales
   , date_dim
   , store
   , (select ca_zip
      from (
               --SELECT substr(ca_zip, 1, 5) ca_zip
               --FROM customer_address
               --WHERE substr(ca_zip, 1, 5) IN (
               --                               '47602', '16704', '35863', '28577', '83910', '36201', ...
               --                               '97462', '18569', '75660', '15475')
               --intersect
               select ca_zip
               from (SELECT substr(ca_zip, 1, 5) ca_zip, count(*) cnt
                     FROM customer_address,
                          customer
                     WHERE ca_address_sk = c_current_addr_sk
                       and c_preferred_cust_flag = 'Y'
                     group by ca_zip
                     having count(*) > 10) A1) A2) V1
where ss_store_sk = s_store_sk
  and ss_sold_date_sk = d_date_sk
  and d_qoy = 2
  and d_year = 1998
--  and (substr(s_zip, 1, 2) = substr(V1.ca_zip, 1, 2)) # This is actually a join condtion -> substr-eq-join
group by s_store_name
order by s_store_name
limit 100;

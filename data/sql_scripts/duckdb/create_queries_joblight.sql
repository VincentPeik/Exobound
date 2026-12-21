CREATE TABLE cast_info (
    id integer NOT NULL PRIMARY KEY,
    person_id integer NOT NULL,
    movie_id integer NOT NULL,
    person_role_id integer,
    note text,
    nr_order integer,
    role_id integer NOT NULL
);

CREATE TABLE movie_companies (
    id integer NOT NULL PRIMARY KEY,
    movie_id integer NOT NULL,
    company_id integer NOT NULL,
    company_type_id integer NOT NULL,
    note text
);

CREATE TABLE movie_info (
    id integer NOT NULL PRIMARY KEY,
    movie_id integer NOT NULL,
    info_type_id integer NOT NULL,
    info text NOT NULL,
    note text
);

CREATE TABLE movie_info_idx (
    id integer NOT NULL PRIMARY KEY,
    movie_id integer NOT NULL,
    info_type_id integer NOT NULL,
    info text NOT NULL,
    note text
);

CREATE TABLE movie_keyword (
    id integer NOT NULL PRIMARY KEY,
    movie_id integer NOT NULL,
    keyword_id integer NOT NULL
);

CREATE TABLE title (
    id integer NOT NULL PRIMARY KEY,
    title text NOT NULL,
    imdb_index character varying(12),
    kind_id integer NOT NULL,
    production_year integer,
    imdb_id integer,
    phonetic_code character varying(5),
    episode_of_id integer,
    season_nr integer,
    episode_nr integer,
    series_years character varying(49),
    md5sum character varying(32)
);

create table stub_table_0
(
    stub_attribute_0 integer,
    stub_attribute_1 integer,
    stub_attribute_2 integer,
    stub_attribute_3 integer,
    stub_attribute_4 integer,
    stub_attribute_5 integer,
    stub_attribute_6 integer,
    stub_attribute_7 integer,
    stub_attribute_8 integer,
    stub_attribute_9 integer,
    primary key (stub_attribute_0)
);

create table stub_table_1
(
    stub_attribute_0 integer,
    stub_attribute_1 integer,
    stub_attribute_2 integer,
    stub_attribute_3 integer,
    stub_attribute_4 integer,
    stub_attribute_5 integer,
    stub_attribute_6 integer,
    stub_attribute_7 integer,
    stub_attribute_8 integer,
    stub_attribute_9 integer,
    primary key (stub_attribute_0)
);

create table stub_table_2
(
    stub_attribute_0 integer,
    stub_attribute_1 integer,
    stub_attribute_2 integer,
    stub_attribute_3 integer,
    stub_attribute_4 integer,
    stub_attribute_5 integer,
    stub_attribute_6 integer,
    stub_attribute_7 integer,
    stub_attribute_8 integer,
    stub_attribute_9 integer,
    primary key (stub_attribute_0)
);
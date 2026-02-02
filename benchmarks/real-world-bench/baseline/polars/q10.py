from pathlib import Path
import polars as pl


RECIPES_CSV = Path("/data/yoonhochoi/rw_data_analysis/lazy_polars/py_cloned_repos/Data-Pipeline/data/recipes-2_2gb.csv")
INGREDIENTS_CSV = Path("/data/yoonhochoi/rw_data_analysis/lazy_polars/py_cloned_repos/Data-Pipeline/data/ingredients-2.csv")
INGREDIENT_RECIPE_CSV = Path("/data/yoonhochoi/rw_data_analysis/lazy_polars/py_cloned_repos/Data-Pipeline/data/ingredient-recipe-2.csv")
recipes = pl.read_csv(RECIPES_CSV)    

database = {}
get_recipes_table = {
    "recipes": recipes.select(
        [
            pl.col("id"),
            pl.col("name"),
            pl.col("description"),
            pl.col("minutes").alias("cooking_minutes"),
            pl.col("cost"),
            pl.col("n_steps"),
            pl.col("steps"),
            pl.col("n_ingredients"),
            pl.col("calories"),
            pl.col("total_fat_pdv"),
            pl.col("sugar_pdv"),
            pl.col("sodium_pdv"),
            pl.col("protein_pdv"),
            pl.col("saturated_fat_pdv"),
            pl.col("carbohydrate_pdv"),
            pl.col("cooking_method"),
            pl.col("course"),
            pl.col("difficulty"),
            pl.col("dish"),
            pl.col("equipment"),
            pl.col("event"),
            pl.col("key_ingredient"),
            pl.col("season"),
        ]
    )
}
database.update(get_recipes_table)

df_category="cuisine"
category_table_name="cuisines"
association_table_name="recipe_cuisines"
association_id="cuisine_id"
category_df = recipes.select(
    pl.col(df_category)
    .map_elements(lambda x: x.split(","))
    .explode()
    .alias("name")
    .drop_nulls()
).unique()    

category_df = category_df.with_row_index("id", offset=1)

cat_dict = category_df.to_dict(as_series=False)
recipe_dict = recipes.select(pl.col("id"), pl.col(df_category)).to_dicts()

recipe_category = [
    {
        f"{association_id}": c_id,
        "recipe_id": recipe["id"],
    }
    for c_id, cat in zip(cat_dict["id"], cat_dict["name"])
        for recipe in recipe_dict
            if cat and recipe[df_category] and cat in recipe[df_category]
]

get_category_table_cuisine =  {
    category_table_name: category_df,
    association_table_name: recipe_category,
}
database.update(get_category_table_cuisine)

df_category="dietary_restrictions"
category_table_name="dietary_restrictions"
association_table_name="recipe_restrictions"
association_id="restriction_id"
category_df = recipes.select(
    pl.col(df_category)
    .map_elements(lambda x: x.split(","))
    .explode()
    .alias("name")
    .drop_nulls()
).unique()    

category_df = category_df.with_row_index("id", offset=1)

cat_dict = category_df.to_dict(as_series=False)
recipe_dict = recipes.select(pl.col("id"), pl.col(df_category)).to_dicts()
recipe_category = [
    {
        f"{association_id}": c_id,
        "recipe_id": recipe["id"],
    }
    for c_id, cat in zip(cat_dict["id"], cat_dict["name"])
    for recipe in recipe_dict
    if cat and recipe[df_category] and cat in recipe[df_category]
]

get_category_table_dietary_restrictions =  {
    category_table_name: category_df,
    association_table_name: recipe_category,
}
database.update(get_category_table_dietary_restrictions)
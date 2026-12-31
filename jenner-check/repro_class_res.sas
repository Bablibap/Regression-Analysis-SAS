/* 100 simulated members with the variable names from third_priyanka.sas.
   Res is the 1-4 city code (Downtown, Suburban, Rural, Other), Edu_level the 1-3 education code. */
data train;
  do ID = 1 to 100;
    woman    = mod(floor(ID / 4), 2);
    Res      = mod(ID, 4) + 1;
    Edu_level = mod(floor(ID / 8), 3) + 1;
    age      = 25 + mod(ID * 7, 40);
    r = mod(ID * 37, 100);
    if Res in (2, 4) then gavethisyear = (r < 70);
    else gavethisyear = (r < 25);
    output;
  end;
  drop r;
run;

title1 'As in the validation step: Res and Edu_level not in CLASS (fitted as numbers)';
proc logistic data=train;
  model gavethisyear(event='1') = woman Edu_level Res age;
run;

title1 'With CLASS, as in the other models of the file';
proc logistic data=train;
  class woman(param=ref ref='0') Edu_level(param=ref ref='3') Res(param=ref ref='4');
  model gavethisyear(event='1') = woman Edu_level Res age;
run;

$input v_uv

#include <bgfx_shader.sh>

SAMPLER2D(s_texColor, 0);
uniform vec4 u_texelSize;

void main()
{
	vec2 texel = u_texelSize.xy;

	vec3 rgbNW = texture2D(s_texColor, v_uv + vec2(-texel.x, -texel.y)).rgb;
	vec3 rgbNE = texture2D(s_texColor, v_uv + vec2( texel.x, -texel.y)).rgb;
	vec3 rgbSW = texture2D(s_texColor, v_uv + vec2(-texel.x,  texel.y)).rgb;
	vec3 rgbSE = texture2D(s_texColor, v_uv + vec2( texel.x,  texel.y)).rgb;
	vec3 rgbM  = texture2D(s_texColor, v_uv).rgb;

	vec3 luma = vec3(0.299, 0.587, 0.114);

	float lumaNW = dot(rgbNW, luma);
	float lumaNE = dot(rgbNE, luma);
	float lumaSW = dot(rgbSW, luma);
	float lumaSE = dot(rgbSE, luma);
	float lumaM  = dot(rgbM,  luma);

	float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
	float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

	vec2 dir;
	dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
	dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

	float dirReduce = max(
		(lumaNW + lumaNE + lumaSW + lumaSE) * 0.25 * 0.5,
		1.0 / 32.0
	);

	float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);

	dir = clamp(dir * rcpDirMin, vec2(-8.0, -8.0), vec2(8.0, 8.0)) * texel;

	vec3 rgbA = 0.5 * (
		texture2D(s_texColor, v_uv + dir * (1.0/3.0 - 0.5)).rgb +
		texture2D(s_texColor, v_uv + dir * (2.0/3.0 - 0.5)).rgb
	);

	vec3 rgbB = rgbA * 0.5 + 0.25 * (
		texture2D(s_texColor, v_uv + dir * -0.5).rgb +
		texture2D(s_texColor, v_uv + dir *  0.5).rgb
	);

	float lumaB = dot(rgbB, luma);

	if ((lumaB < lumaMin) || (lumaB > lumaMax))
		gl_FragColor = vec4(rgbA, 1.0);
	else
		gl_FragColor = vec4(rgbB, 1.0);
}

$input v_normal

#include <bgfx_shader.sh>

uniform vec4 u_tint;

void main()
{
	vec3 n = normalize(v_normal);
	vec3 lightDir = normalize(vec3(0.3, 0.5, 1.0));
	float diff = max(dot(n, lightDir), 0.0);
	float light = 0.25 + 0.75 * diff;
	gl_FragColor = vec4(u_tint.rgb * light, u_tint.a);
}
